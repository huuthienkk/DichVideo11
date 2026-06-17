import hashlib
import json
import os
import shutil
import sqlite3
from typing import Any, Dict, List, Optional
from common.logging import get_logger

logger = get_logger("cache.manager")

class CacheManager:
    """
    CacheManager manages file and metadata caching across pipeline stages.
    It hashes inputs, stores config parameters, and validates outputs using
    SQLite-backed index metadata and SHA-256 file hashes.
    """
    def __init__(self, cache_dir: str):
        self.cache_dir = os.path.abspath(cache_dir)
        self.files_dir = os.path.join(self.cache_dir, "files")
        self.db_path = os.path.join(self.cache_dir, "cache.db")
        
        # Ensure directories exist
        os.makedirs(self.files_dir, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    stage_name TEXT NOT NULL,
                    parameters TEXT NOT NULL,
                    output_metadata TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_files (
                    cache_key TEXT,
                    role TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    FOREIGN KEY(cache_key) REFERENCES cache_entries(cache_key)
                )
            """)
            conn.commit()

    @staticmethod
    def compute_file_hash(file_path: str) -> str:
        """
        Computes SHA-256 hash of a file.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found for hashing: {file_path}")
        
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def compute_stage_key(
        self,
        stage_name: str,
        parameters: Dict[str, Any],
        input_file_paths: Optional[List[str]] = None,
        upstream_keys: Optional[List[str]] = None
    ) -> str:
        """
        Computes SHA-256 cache key based on stage name, parameters, inputs, and dependencies.
        """
        hasher = hashlib.sha256()
        
        # 1. Feed stage name and parameters
        param_str = json.dumps(parameters, sort_keys=True)
        hasher.update(f"stage:{stage_name}\n".encode("utf-8"))
        hasher.update(f"params:{param_str}\n".encode("utf-8"))
        
        # 2. Feed input file hashes
        if input_file_paths:
            for path in sorted(input_file_paths):
                if os.path.exists(path):
                    file_hash = self.compute_file_hash(path)
                    hasher.update(f"file:{os.path.basename(path)}:{file_hash}\n".encode("utf-8"))
                
        # 3. Feed upstream cache keys
        if upstream_keys:
            for key in upstream_keys:
                hasher.update(f"upstream:{key}\n".encode("utf-8"))
                
        return hasher.hexdigest()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """
        Checks cache database and file system for a given key.
        Returns metadata and output file paths if hit, else None.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("SELECT * FROM cache_entries WHERE cache_key = ?", (cache_key,))
            entry = cursor.fetchone()
            if not entry:
                return None
                
            cursor.execute("SELECT role, file_path, file_hash FROM cache_files WHERE cache_key = ?", (cache_key,))
            files_rows = cursor.fetchall()
            
            # Verify file integrity
            output_files = {}
            for row in files_rows:
                cached_file_path = row["file_path"]
                # Resolve relative path to files_dir
                abs_cached_path = os.path.join(self.files_dir, cached_file_path)
                
                if not os.path.exists(abs_cached_path):
                    logger.warning("Cache entry found but file does not exist on disk", cache_key=cache_key, file=abs_cached_path)
                    return None
                    
                # Verify hash matches DB record
                current_hash = self.compute_file_hash(abs_cached_path)
                if current_hash != row["file_hash"]:
                    logger.warning("Cache file hash mismatch, invalidating entry", cache_key=cache_key, file=abs_cached_path)
                    return None
                    
                output_files[row["role"]] = abs_cached_path
                
            return {
                "stage_name": entry["stage_name"],
                "parameters": json.loads(entry["parameters"]),
                "metadata": json.loads(entry["output_metadata"]),
                "files": output_files
            }

    def put(
        self,
        cache_key: str,
        stage_name: str,
        parameters: Dict[str, Any],
        output_metadata: Dict[str, Any],
        output_files: Dict[str, str]
    ) -> Dict[str, str]:
        """
        Copies output files to cache directory, registers entry in DB.
        Returns paths to the cached files.
        """
        cached_paths = {}
        file_hashes = {}
        
        # 1. Copy files to cache directory
        for role, temp_path in output_files.items():
            if not os.path.exists(temp_path):
                raise FileNotFoundError(f"Cannot cache non-existent file: {temp_path}")
            
            file_hash = self.compute_file_hash(temp_path)
            _, ext = os.path.splitext(temp_path)
            cached_filename = f"{cache_key}_{role}{ext}"
            target_path = os.path.join(self.files_dir, cached_filename)
            
            shutil.copy2(temp_path, target_path)
            cached_paths[role] = target_path
            file_hashes[role] = file_hash

        # 2. Write to SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache_entries (cache_key, stage_name, parameters, output_metadata) VALUES (?, ?, ?, ?)",
                (cache_key, stage_name, json.dumps(parameters), json.dumps(output_metadata))
            )
            conn.execute("DELETE FROM cache_files WHERE cache_key = ?", (cache_key,))
            
            for role, target_path in cached_paths.items():
                rel_filename = os.path.basename(target_path)
                conn.execute(
                    "INSERT INTO cache_files (cache_key, role, file_path, file_hash) VALUES (?, ?, ?, ?)",
                    (cache_key, role, rel_filename, file_hashes[role])
                )
            conn.commit()
            
        logger.info("Successfully cached stage output", stage_name=stage_name, cache_key=cache_key)
        return cached_paths
