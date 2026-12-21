from crdefects.config import Settings, parse_env_file


def test_settings_read_prefixed_env_vars(tmp_path):
    settings = Settings.from_env(
        {
            "CRD_HOLDOUT_CUTOFF": "2025-01-01",
            "CRD_FP_BUDGET_PER_PR": "2.5",
            "CRD_TOP_K_FILES": "3",
            "CRD_DEVICE": "cuda",
        }
    )
    assert settings.holdout_cutoff == "2025-01-01"
    assert settings.fp_budget_per_pr == 2.5
    assert settings.top_k_files == 3
    assert settings.device == "cuda"


def test_settings_fall_back_to_safe_local_defaults():
    settings = Settings.from_env({})
    assert settings.top_k_files == 5
    assert settings.api_port == 8000


def test_parse_env_file_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# comment\n\nCRD_DEVICE=cuda\nCRD_LOG_LEVEL="DEBUG"\n', encoding="utf-8")
    values = parse_env_file(path)
    assert values == {"CRD_DEVICE": "cuda", "CRD_LOG_LEVEL": "DEBUG"}
