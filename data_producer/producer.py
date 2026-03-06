"""
Data Producer Module

Fetches live air quality data from OpenAQ API and pushes to Redis Stream.
Runs continuously, fetching data every 60 seconds.
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

import requests
import redis
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
# OpenAQ v2 API - measurements endpoint (latest endpoint is deprecated)
OPENAQ_API_URL = "https://api.openaq.org/v2/measurements"
STREAM_NAME = "air_quality_stream"
QUEUE_NAME = "air_quality_queue"  # Fallback for Redis < 5.0
FETCH_INTERVAL = 60  # seconds

# Global flag to track which Redis method is available
USE_STREAMS = None


def get_redis_client() -> redis.Redis:
    """
    Connect to Redis using REDIS_URL from environment.
    
    Returns:
        redis.Redis: Redis client instance
    """
    return redis.from_url(REDIS_URL, decode_responses=True)


def fetch_air_quality_data(limit: int = 100) -> Optional[List[Dict]]:
    """
    Fetch air quality data from OpenAQ API.
    Falls back to synthetic data if API is unavailable.
    
    Args:
        limit: Maximum number of records to fetch
        
    Returns:
        List of air quality measurements or synthetic data if API fails
    """
    try:
        # Use measurements endpoint with parameters for US data
        params = {
            "limit": limit,
            "has_geo": "true",
            "sort": "desc",
            "order_by": "lastUpdated"
        }
        response = requests.get(OPENAQ_API_URL, params=params, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        results = data.get("results", [])
        
        if results:
            print(f"[INFO] Fetched {len(results)} records from OpenAQ Measurements API")
            return results
        else:
            print(f"[WARNING] No results from API, using synthetic data")
            return generate_synthetic_data(limit)
    
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Failed to fetch data from OpenAQ API: {e}")
        print(f"[WARNING] Falling back to synthetic data")
        return generate_synthetic_data(limit)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Failed to parse API response: {e}")
        print(f"[WARNING] Falling back to synthetic data")
        return generate_synthetic_data(limit)


def generate_synthetic_data(count: int = 50) -> List[Dict]:
    """
    Generate synthetic air quality data for testing when API is unavailable.
    
    Args:
        count: Number of synthetic records to generate
        
    Returns:
        List of synthetic air quality records
    """
    import random
    
    cities = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix", 
              "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
              "Austin", "Jacksonville", "Seattle", "Denver", "Boston"]
    
    locations = ["Downtown", "Airport", "Industrial", "Residential", "Park"]
    
    parameters = ["pm25", "pm10", "o3", "no2", "so2", "co"]
    
    synthetic = []
    for i in range(count):
        city = random.choice(cities)
        location = f"{city} {random.choice(locations)}"
        
        record = {
            "location": location,
            "city": city,
            "country": "US",
            "parameter": random.choice(parameters),
            "value": round(random.uniform(10, 150), 2),
            "unit": "µg/m³",
            "date": {
                "utc": datetime.utcnow().isoformat() + "Z"
            },
            "coordinates": {
                "latitude": round(random.uniform(25, 49), 4),
                "longitude": round(random.uniform(-125, -65), 4)
            }
        }
        synthetic.append(record)
    
    return synthetic


def clean_record(record: Dict) -> Optional[Dict]:
    """
    Clean and validate a single air quality record.
    Handles both /latest and /measurements API response formats.
    
    Args:
        record: Raw record from OpenAQ API
        
    Returns:
        Cleaned record or None if invalid
    """
    try:
        # Handle /measurements endpoint response format
        timestamp = record.get("date", {})
        if isinstance(timestamp, dict):
            timestamp_str = timestamp.get("utc", "")
        else:
            timestamp_str = str(timestamp)
        
        # Extract location info
        location_obj = record.get("location", {})
        if isinstance(location_obj, dict):
            location = location_obj.get("name", "")
        else:
            location = str(location_obj)
        
        city_obj = record.get("city", {})
        if isinstance(city_obj, dict):
            city = city_obj.get("name", "")
        else:
            city = str(city_obj) if city_obj else ""
        
        country = record.get("country", "")
        
        param_obj = record.get("parameter", {})
        if isinstance(param_obj, dict):
            parameter = param_obj.get("id", "") or param_obj.get("name", "")
        else:
            parameter = str(param_obj)
        
        value = record.get("value")
        unit = record.get("unit", "")
        
        # Coordinates
        coords = record.get("coordinates", {})
        if isinstance(coords, dict):
            latitude = coords.get("latitude")
            longitude = coords.get("longitude")
        else:
            latitude = None
            longitude = None
        
        # Ensure we have valid location data
        if not location:
            location = f"{city}, {country}" if city and country else "Unknown"
        
        cleaned = {
            "location": location,
            "city": city,
            "country": country,
            "parameter": parameter,
            "value": value,
            "unit": unit,
            "timestamp": timestamp_str,
            "latitude": latitude,
            "longitude": longitude,
        }
        
        # Validate required fields
        if not all([cleaned["location"], cleaned["parameter"], cleaned["timestamp"]]):
            return None
        
        # Validate numeric values
        if cleaned["value"] is not None:
            cleaned["value"] = float(cleaned["value"])
        
        if cleaned["latitude"] is not None:
            cleaned["latitude"] = float(cleaned["latitude"])
        
        if cleaned["longitude"] is not None:
            cleaned["longitude"] = float(cleaned["longitude"])
        
        return cleaned
    
    except (KeyError, ValueError, TypeError) as e:
        print(f"[WARNING] Failed to clean record: {e}")
        return None


def push_to_redis_stream(redis_client: redis.Redis, records: List[Dict]) -> int:
    """
    Push cleaned records to Redis Stream (or list if streams not available).
    Automatically detects and uses appropriate Redis data structure.
    
    Args:
        redis_client: Redis client instance
        records: List of cleaned records
        
    Returns:
        Number of records successfully pushed
    """
    global USE_STREAMS
    
    pushed_count = 0
    
    for record in records:
        try:
            # Create message as JSON string
            message = {str(k): str(v) for k, v in record.items()}
            message_json = json.dumps(message)
            
            # Try using streams first (Redis 5.0+)
            if USE_STREAMS is None:
                try:
                    stream_id = redis_client.xadd(STREAM_NAME, message)
                    USE_STREAMS = True
                    print(f"[INFO] Using Redis Streams (XADD)")
                except redis.ResponseError as e:
                    if "unknown command" in str(e).lower() or "err" in str(e).lower():
                        USE_STREAMS = False
                        print(f"[WARNING] Redis Streams not available, falling back to Lists (LPUSH)")
                        # Push to list instead
                        redis_client.lpush(QUEUE_NAME, message_json)
                    else:
                        raise
            elif USE_STREAMS:
                # Use streams
                stream_id = redis_client.xadd(STREAM_NAME, message)
            else:
                # Use lists
                redis_client.lpush(QUEUE_NAME, message_json)
            
            pushed_count += 1
            print(f"[INFO] Pushed record to {'stream' if USE_STREAMS else 'queue'}: "
                  f"Location: {record['location']}, Parameter: {record['parameter']}, "
                  f"Value: {record['value']}")
        
        except redis.RedisError as e:
            print(f"[ERROR] Failed to push record to Redis: {e}")
        except Exception as e:
            print(f"[ERROR] Unexpected error pushing record: {e}")
    
    return pushed_count


def run_producer():
    """
    Main producer loop - fetches and pushes data continuously.
    
    Fetches air quality data every FETCH_INTERVAL seconds,
    cleans it, and pushes to Redis Stream.
    """
    print(f"[INFO] Starting Data Producer...")
    print(f"[INFO] Redis URL: {REDIS_URL}")
    print(f"[INFO] Stream/Queue: {STREAM_NAME} (auto-detecting best method)")
    print(f"[INFO] API Endpoint: {OPENAQ_API_URL}")
    print(f"[INFO] Fetch interval: {FETCH_INTERVAL} seconds")
    print()
    
    # Test Redis connection
    try:
        redis_client = get_redis_client()
        redis_client.ping()
        print("[SUCCESS] Connected to Redis!")
    except redis.RedisError as e:
        print(f"[CRITICAL] Failed to connect to Redis: {e}")
        return
    
    iteration = 0
    consecutive_api_failures = 0
    
    try:
        while True:
            iteration += 1
            timestamp = datetime.utcnow().isoformat()
            print(f"\n[{timestamp}] Iteration {iteration}")
            print("-" * 80)
            
            # Fetch data from API
            raw_records = fetch_air_quality_data()
            
            if raw_records is None or len(raw_records) == 0:
                consecutive_api_failures += 1
                print(f"[WARNING] Skipping this iteration due to API error (failure #{consecutive_api_failures})")
                time.sleep(FETCH_INTERVAL)
                continue
            
            # Reset failure counter on success
            consecutive_api_failures = 0
            
            # Check if data is synthetic
            is_synthetic = all(
                not isinstance(r.get('date'), dict) or 'utc' not in r.get('date', {})
                for r in raw_records[:3]
            )
            
            data_source = "Synthetic Data (API unavailable)" if is_synthetic else "OpenAQ API"
            print(f"[INFO] Fetched {len(raw_records)} records from {data_source}")
            
            # Clean records
            cleaned_records = []
            for record in raw_records:
                cleaned = clean_record(record)
                if cleaned:
                    cleaned_records.append(cleaned)
            
            print(f"[INFO] Cleaned {len(cleaned_records)} records (discarded {len(raw_records) - len(cleaned_records)})")
            
            # Push to Redis
            if cleaned_records:
                pushed_count = push_to_redis_stream(redis_client, cleaned_records)
                print(f"[SUCCESS] Successfully pushed {pushed_count}/{len(cleaned_records)} records")
            else:
                print("[WARNING] No valid records to push")
            
            # Wait before next iteration
            print(f"\n[INFO] Waiting {FETCH_INTERVAL} seconds until next fetch...")
            time.sleep(FETCH_INTERVAL)
    
    except KeyboardInterrupt:
        print("\n[INFO] Producer stopped by user")
    except Exception as e:
        print(f"[CRITICAL] Unexpected error in producer loop: {e}")
    finally:
        redis_client.close()
        print("[INFO] Redis connection closed")


if __name__ == "__main__":
    run_producer()
