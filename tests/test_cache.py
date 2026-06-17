import os
import tempfile
import pytest
from cache.manager import CacheManager

def test_cache_key_determinism():
    with tempfile.TemporaryDirectory() as temp_dir:
        manager = CacheManager(temp_dir)

        # Create dummy file
        f_path = os.path.join(temp_dir, "input.txt")
        with open(f_path, "w") as f:
            f.write("hello world")

        # Test key determinism
        params = {"model": "large", "beam_size": 5}
        key1 = manager.compute_stage_key("asr", params, [f_path])
        key2 = manager.compute_stage_key("asr", params, [f_path])
        assert key1 == key2

        # Changing parameters changes the key
        params_alt = {"model": "large", "beam_size": 3}
        key3 = manager.compute_stage_key("asr", params_alt, [f_path])
        assert key1 != key3

        # Changing file content changes the key
        with open(f_path, "w") as f:
            f.write("hello world modified")
        key4 = manager.compute_stage_key("asr", params, [f_path])
        assert key1 != key4


def test_cache_put_and_get():
    with tempfile.TemporaryDirectory() as temp_dir:
        manager = CacheManager(temp_dir)
        
        # Temp file to put into cache
        temp_out = os.path.join(temp_dir, "temp_out.txt")
        with open(temp_out, "w") as f:
            f.write("stage output content")

        cache_key = "test_key_abc123"
        params = {"param1": "val1"}
        meta = {"items_processed": 12}
        
        # Cache put
        cached_paths = manager.put(
            cache_key=cache_key,
            stage_name="test_stage",
            parameters=params,
            output_metadata=meta,
            output_files={"result_txt": temp_out}
        )

        assert "result_txt" in cached_paths
        assert os.path.exists(cached_paths["result_txt"])

        # Cache get
        hit = manager.get(cache_key)
        assert hit is not None
        assert hit["stage_name"] == "test_stage"
        assert hit["parameters"] == params
        assert hit["metadata"] == meta
        assert hit["files"]["result_txt"] == cached_paths["result_txt"]


def test_cache_integrity_validation():
    with tempfile.TemporaryDirectory() as temp_dir:
        manager = CacheManager(temp_dir)
        
        temp_out = os.path.join(temp_dir, "temp_out.txt")
        with open(temp_out, "w") as f:
            f.write("data")

        cache_key = "integrity_key"
        
        cached_paths = manager.put(
            cache_key=cache_key,
            stage_name="stage",
            parameters={},
            output_metadata={},
            output_files={"file": temp_out}
        )

        target_file = cached_paths["file"]
        assert os.path.exists(target_file)
        assert manager.get(cache_key) is not None

        # Corrupt file content -> hash mismatch -> should result in a cache miss
        with open(target_file, "w") as f:
            f.write("corrupted data")
        
        assert manager.get(cache_key) is None

        # Delete file -> should result in a cache miss
        os.remove(target_file)
        assert manager.get(cache_key) is None
