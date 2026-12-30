def test_filtered_cohere_snapshot(monkeypatch, tmp_path):
    import huggingface_hub

    from speaker_transcribe.hub import local_repo_snapshot

    def snapshot(repo, *, local_files_only, allow_patterns=None):
        assert local_files_only
        assert allow_patterns == ["model.safetensors"]
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    assert local_repo_snapshot("model", "model.safetensors") is None
    (tmp_path / "model.safetensors").touch()
    assert local_repo_snapshot("model", "model.safetensors") == tmp_path
