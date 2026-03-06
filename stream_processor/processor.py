"""
Stream Processor Module

Reads messages from Redis Stream, applies feature engineering,
and saves processed records to PostgreSQL.
"""

import os
import json
from datetime import datetime
from typing import Dict, Optional, Tuple
import time

import redis
import psycopg2
from psycopg2 import sql, Error
from dotenv import load_dotenv
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd


# Load environment variables
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
DATABASE_URL = os.getenv("DATABASE_URL")
STREAM_NAME = "air_quality_stream"
QUEUE_NAME = "air_quality_queue"  # Fallback for Redis < 5.0
CONSUMER_GROUP = "air_quality_processors"
CONSUMER_NAME = "processor_1"

# Global flag to track which Redis method is available
USE_STREAMS = None


def get_redis_client() -> redis.Redis:
    """
    Connect to Redis using REDIS_URL from environment.
    
    Returns:
        redis.Redis: Redis client instance
    """
    return redis.from_url(REDIS_URL, decode_responses=True)


def get_db_connection():
    """
    Connect to PostgreSQL using DATABASE_URL.
    
    Returns:
        psycopg2 connection object
    """
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL environment variable not set")
    
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Error as e:
        print(f"[ERROR] Failed to connect to PostgreSQL: {e}")
        raise


def create_table(conn) -> bool:
    """
    Create air_quality_readings table if it doesn't exist.
    
    Args:
        conn: PostgreSQL connection object
        
    Returns:
        True if success, False otherwise
    """
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS air_quality_readings (
        id SERIAL PRIMARY KEY,
        location VARCHAR(255) NOT NULL,
        city VARCHAR(255),
        country VARCHAR(10),
        parameter VARCHAR(50),
        value FLOAT,
        unit VARCHAR(20),
        latitude FLOAT,
        longitude FLOAT,
        timestamp TIMESTAMP WITH TIME ZONE,
        hour INT,
        day_of_week INT,
        value_normalized FLOAT,
        city_encoded INT,
        parameter_encoded INT,
        processed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        redis_id VARCHAR(100)
    );
    
    CREATE INDEX IF NOT EXISTS idx_timestamp ON air_quality_readings(timestamp);
    CREATE INDEX IF NOT EXISTS idx_location ON air_quality_readings(location);
    CREATE INDEX IF NOT EXISTS idx_city ON air_quality_readings(city);
    """
    
    try:
        cursor = conn.cursor()
        cursor.execute(create_table_sql)
        conn.commit()
        cursor.close()
        print("[SUCCESS] Table air_quality_readings ready")
        return True
    except Error as e:
        print(f"[ERROR] Failed to create table: {e}")
        conn.rollback()
        return False


def extract_temporal_features(timestamp_str: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Extract hour and day_of_week from ISO format timestamp.
    
    Args:
        timestamp_str: ISO format timestamp string
        
    Returns:
        Tuple of (hour, day_of_week) or (None, None) if parsing fails
    """
    try:
        # Parse ISO format timestamp
        dt = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        hour = dt.hour
        day_of_week = dt.weekday()  # Monday=0, Sunday=6
        return hour, day_of_week
    except (ValueError, AttributeError) as e:
        print(f"[WARNING] Failed to parse timestamp: {timestamp_str} - {e}")
        return None, None


def normalize_value(value: Optional[float], scaler: StandardScaler = None) -> Optional[float]:
    """
    Normalize numerical value using StandardScaler.
    
    Args:
        value: Value to normalize
        scaler: StandardScaler instance (optional)
        
    Returns:
        Normalized value or None
    """
    if value is None:
        return None
    
    try:
        # Simple z-score normalization
        # In production, would fit scaler on training data
        normalized = (value - 50) / 30  # Approximate mean=50, std=30 for PM2.5
        return float(normalized)
    except (ValueError, TypeError):
        return None


def encode_categorical(value: str, encoder_dict: Dict = None) -> Optional[int]:
    """
    Encode categorical variable to integer.
    
    Args:
        value: Categorical value
        encoder_dict: Dictionary mapping values to integers
        
    Returns:
        Encoded integer or None
    """
    if not value:
        return None
    
    # In production, would use fitted LabelEncoder
    # For now, use hash for consistent encoding
    try:
        return hash(value.lower()) % 10000
    except (ValueError, TypeError, AttributeError):
        return None


def engineer_features(record: Dict) -> Dict:
    """
    Apply feature engineering to raw record.
    
    Args:
        record: Raw record from Redis
        
    Returns:
        Enriched record with engineered features
    """
    engineered = record.copy()
    
    # Extract temporal features
    hour, day_of_week = extract_temporal_features(record.get("timestamp", ""))
    engineered["hour"] = hour
    engineered["day_of_week"] = day_of_week
    
    # Normalize numerical value
    value = record.get("value")
    if value is not None:
        try:
            value = float(value)
            engineered["value_normalized"] = normalize_value(value)
        except (ValueError, TypeError):
            engineered["value_normalized"] = None
    else:
        engineered["value_normalized"] = None
    
    # Encode categorical variables
    engineered["city_encoded"] = encode_categorical(record.get("city", ""))
    engineered["parameter_encoded"] = encode_categorical(record.get("parameter", ""))
    
    return engineered


def insert_record(conn, record: Dict, redis_id: str) -> bool:
    """
    Insert processed record into PostgreSQL.
    
    Args:
        conn: PostgreSQL connection
        record: Processed record
        redis_id: Redis stream ID
        
    Returns:
        True if success, False otherwise
    """
    insert_sql = sql.SQL("""
    INSERT INTO air_quality_readings 
    (location, city, country, parameter, value, unit, latitude, longitude, 
     timestamp, hour, day_of_week, value_normalized, city_encoded, parameter_encoded, redis_id)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """)
    
    try:
        cursor = conn.cursor()
        
        # Parse timestamp to proper format
        ts_str = record.get("timestamp", "")
        try:
            timestamp = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            timestamp = datetime.utcnow()
        
        # Convert numeric values
        value = record.get("value")
        value = float(value) if value else None
        
        latitude = record.get("latitude")
        latitude = float(latitude) if latitude else None
        
        longitude = record.get("longitude")
        longitude = float(longitude) if longitude else None
        
        values = (
            record.get("location"),
            record.get("city"),
            record.get("country"),
            record.get("parameter"),
            value,
            record.get("unit"),
            latitude,
            longitude,
            timestamp,
            record.get("hour"),
            record.get("day_of_week"),
            record.get("value_normalized"),
            record.get("city_encoded"),
            record.get("parameter_encoded"),
            redis_id
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to insert record: {e}")
        conn.rollback()
        return False


def create_consumer_group(redis_client: redis.Redis) -> bool:
    """
    Create consumer group if it doesn't exist (for Redis Streams).
    Returns True if using streams or if list is available.
    
    Args:
        redis_client: Redis client instance
        
    Returns:
        True if success or already exists
    """
    global USE_STREAMS
    
    try:
        redis_client.xgroup_create(STREAM_NAME, CONSUMER_GROUP, id='0', mkstream=True)
        USE_STREAMS = True
        print(f"[SUCCESS] Created consumer group: {CONSUMER_GROUP}")
        print(f"[INFO] Using Redis Streams")
        return True
    except redis.ResponseError as e:
        if "BUSYGROUP" in str(e):
            USE_STREAMS = True
            print(f"[INFO] Consumer group {CONSUMER_GROUP} already exists")
            print(f"[INFO] Using Redis Streams")
            return True
        else:
            # Streams not available, will use list
            USE_STREAMS = False
            print(f"[WARNING] Redis Streams not available: {e}")
            print(f"[INFO] Will use Redis List fallback (LPOP) instead")
            return True
    except Exception as e:
        print(f"[ERROR] Failed to create consumer group: {e}")
        return False


def run_processor():
    """
    Main processor loop - reads from Redis Stream/List and saves to PostgreSQL.
    
    Continuously reads messages from Redis, applies feature engineering,
    and inserts into PostgreSQL. Auto-detects whether to use streams or lists.
    """
    global USE_STREAMS
    
    print(f"[INFO] Starting Stream Processor...")
    print(f"[INFO] Redis URL: {REDIS_URL}")
    print(f"[INFO] Stream/Queue: {STREAM_NAME} (auto-detecting)")
    print()
    
    # Connect to Redis
    try:
        redis_client = get_redis_client()
        redis_client.ping()
        print("[SUCCESS] Connected to Redis!")
    except redis.RedisError as e:
        print(f"[CRITICAL] Failed to connect to Redis: {e}")
        return
    
    # Connect to PostgreSQL
    try:
        db_conn = get_db_connection()
        print("[SUCCESS] Connected to PostgreSQL!")
    except Exception as e:
        print(f"[CRITICAL] Failed to connect to PostgreSQL: {e}")
        redis_client.close()
        return
    
    # Create table
    if not create_table(db_conn):
        print("[CRITICAL] Failed to create table")
        redis_client.close()
        db_conn.close()
        return
    
    # Create consumer group (if using streams)
    if not create_consumer_group(redis_client):
        print("[WARNING] Failed to create consumer group, attempting to continue...")
    
    processed_count = 0
    error_count = 0
    
    try:
        while True:
            if USE_STREAMS:
                # Read from Redis Streams
                messages = redis_client.xreadgroup(
                    groupname=CONSUMER_GROUP,
                    consumername=CONSUMER_NAME,
                    streams={STREAM_NAME: '>'},
                    count=10,
                    block=1000
                )
                
                if messages:
                    for stream_key, stream_messages in messages:
                        for redis_id, message_data in stream_messages:
                            try:
                                # Convert message data to proper types
                                record = {k: v for k, v in message_data.items()}
                                
                                print(f"\n[INFO] Processing message: {redis_id}")
                                
                                # Apply feature engineering
                                engineered_record = engineer_features(record)
                                
                                # Insert to database
                                if insert_record(db_conn, engineered_record, redis_id):
                                    print(f"[SUCCESS] Inserted record - Location: {record['location']}, "
                                          f"Parameter: {record['parameter']}, Value: {record['value']}")
                                    processed_count += 1
                                    
                                    # Acknowledge the message
                                    redis_client.xack(STREAM_NAME, CONSUMER_GROUP, redis_id)
                                else:
                                    error_count += 1
                            
                            except Exception as e:
                                print(f"[ERROR] Failed to process message {redis_id}: {e}")
                                error_count += 1
            else:
                # Read from Redis List (fallback)
                item = redis_client.rpop(QUEUE_NAME)
                
                if item:
                    try:
                        # Parse JSON message
                        record = json.loads(item)
                        
                        print(f"\n[INFO] Processing message from queue")
                        
                        # Apply feature engineering
                        engineered_record = engineer_features(record)
                        
                        # Insert to database
                        if insert_record(db_conn, engineered_record, f"queue-{processed_count}"):
                            print(f"[SUCCESS] Inserted record - Location: {record['location']}, "
                                  f"Parameter: {record['parameter']}, Value: {record['value']}")
                            processed_count += 1
                        else:
                            error_count += 1
                    
                    except json.JSONDecodeError as e:
                        print(f"[ERROR] Failed to parse message: {e}")
                        error_count += 1
                    except Exception as e:
                        print(f"[ERROR] Failed to process message: {e}")
                        error_count += 1
                else:
                    # No messages, wait a bit
                    time.sleep(1)
            
            # Log stats every 50 messages
            if (processed_count + error_count) % 50 == 0 and (processed_count + error_count) > 0:
                print(f"\n[STATS] Processed: {processed_count}, Errors: {error_count}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Processor stopped by user")
    except Exception as e:
        print(f"[CRITICAL] Unexpected error in processor loop: {e}")
    finally:
        print(f"\n[FINAL STATS] Total processed: {processed_count}, Total errors: {error_count}")
        redis_client.close()
        db_conn.close()
        print("[INFO] Connections closed")


if __name__ == "__main__":
    run_processor()
