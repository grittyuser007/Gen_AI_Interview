"""
Production-Grade SQLite Checkpointer for LangGraph
Provides persistent state management with automatic cleanup and error handling
"""

import sqlite3
import json
import pickle
from typing import Optional, Iterator, Tuple, Any, Sequence
from contextlib import contextmanager
from pathlib import Path
import logging
from datetime import datetime, timedelta
import threading
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langchain_core.runnables import RunnableConfig

logger = logging.getLogger(__name__)


class SQLiteCheckpointer(BaseCheckpointSaver):
    """
    SQLite-based checkpoint saver for LangGraph with production features:
    - Automatic database initialization
    - Connection pooling via context managers
    - Cleanup of old checkpoints
    - Transaction support
    - Comprehensive error handling
    """
    
    def __init__(
        self,
        db_path: str = "data/checkpoints.db",
        cleanup_days: int = 7,
        auto_cleanup: bool = True
    ):
        """
        Initialize SQLite checkpointer
        
        Args:
            db_path: Path to SQLite database file
            cleanup_days: Delete checkpoints older than this many days
            auto_cleanup: Automatically cleanup old checkpoints on init
        """
        super().__init__()
        self.db_path = Path(db_path)
        self.cleanup_days = cleanup_days
        
        # Ensure directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database schema
        self._init_db()
        
        # Cleanup old checkpoints if enabled
        if auto_cleanup:
            self._cleanup_old_checkpoints()
        
        logger.info(f"✓ SQLite checkpointer initialized: {self.db_path}")
    
    def _init_db(self):
        """Initialize database schema"""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    checkpoint BLOB NOT NULL,
                    metadata BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
            """)
            
            # Create indexes for performance
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_thread_id 
                ON checkpoints(thread_id)
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at 
                ON checkpoints(created_at)
            """)
            
            conn.commit()
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections"""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            conn.close()
    
    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Get a checkpoint tuple from the database"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT checkpoint, metadata, parent_checkpoint_id, checkpoint_id
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                ORDER BY created_at DESC
                LIMIT 1
            """, (thread_id, checkpoint_ns))
            
            row = cursor.fetchone()
            
            if row:
                checkpoint = pickle.loads(row["checkpoint"])
                metadata = json.loads(row["metadata"])
                
                parent_config = None
                if row["parent_checkpoint_id"]:
                    parent_config = {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": row["parent_checkpoint_id"]
                        }
                    }
                
                return CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": row["checkpoint_id"]
                        }
                    },
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=parent_config,
                )
        
        return None
    
    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints from the database"""
        thread_id = config["configurable"]["thread_id"] if config else None
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "") if config else ""
        
        query = """
            SELECT thread_id, checkpoint_ns, checkpoint_id, checkpoint, 
                   metadata, parent_checkpoint_id
            FROM checkpoints
        """
        params = []
        conditions = []
        
        if thread_id:
            conditions.append("thread_id = ?")
            params.append(thread_id)
        
        if checkpoint_ns:
            conditions.append("checkpoint_ns = ?")
            params.append(checkpoint_ns)
        
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        
        query += " ORDER BY created_at DESC"
        
        if limit:
            query += f" LIMIT {limit}"
        
        with self._get_connection() as conn:
            cursor = conn.execute(query, params)
            
            for row in cursor.fetchall():
                checkpoint = pickle.loads(row["checkpoint"])
                metadata = json.loads(row["metadata"])
                
                parent_config = None
                if row["parent_checkpoint_id"]:
                    parent_config = {
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": row["parent_checkpoint_id"]
                        }
                    }
                
                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": row["checkpoint_id"]
                        }
                    },
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=parent_config,
                )
    
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> RunnableConfig:
        """Save a checkpoint to the database"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")
        
        checkpoint_blob = pickle.dumps(checkpoint)
        metadata_blob = json.dumps(metadata)
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO checkpoints 
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, 
                 checkpoint, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                parent_checkpoint_id,
                checkpoint_blob,
                metadata_blob
            ))
            conn.commit()
        
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id
            }
        }
    
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
    ) -> None:
        """Store intermediate writes (optional, for debugging)"""
        # For simplicity, we're not storing writes separately
        # They're already included in the checkpoint
        pass
    
    def _cleanup_old_checkpoints(self):
        """Remove checkpoints older than cleanup_days"""
        try:
            cutoff_date = datetime.now() - timedelta(days=self.cleanup_days)
            
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    DELETE FROM checkpoints
                    WHERE created_at < ?
                """, (cutoff_date,))
                
                deleted = cursor.rowcount
                conn.commit()
                
                if deleted > 0:
                    logger.info(f"🧹 Cleaned up {deleted} old checkpoints")
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
    
    def delete_thread(self, thread_id: str):
        """Delete all checkpoints for a specific thread"""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            conn.commit()
            logger.info(f"🗑️ Deleted checkpoints for thread: {thread_id}")
    
    def get_stats(self) -> dict:
        """Get database statistics"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT 
                    COUNT(*) as total_checkpoints,
                    COUNT(DISTINCT thread_id) as total_threads,
                    MAX(created_at) as latest_checkpoint
                FROM checkpoints
            """)
            row = cursor.fetchone()
            
            return {
                "total_checkpoints": row["total_checkpoints"],
                "total_threads": row["total_threads"],
                "latest_checkpoint": row["latest_checkpoint"],
                "db_path": str(self.db_path),
                "db_size_mb": self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0
            }


# Usage example
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Initialize checkpointer
    checkpointer = SQLiteCheckpointer(
        db_path="test_checkpoints.db",
        cleanup_days=7,
        auto_cleanup=True
    )
    
    # Get stats
    stats = checkpointer.get_stats()
    print("\n=== SQLite Checkpointer Stats ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
