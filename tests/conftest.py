import pytest


@pytest.fixture(autouse=True)
def isolate_user_config(tmp_path_factory, monkeypatch):
    """Keep tests from touching live Kinfer/OpenCode/Codex/Claude config files."""
    home = tmp_path_factory.mktemp('home')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(home / '.config'))
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(home / '.config' / 'kinfer' / 'accounts.env'))
    for var in ('OPENCODE_CONFIG', 'CODEX_HOME', 'PI_CODING_AGENT_DIR', 'CLAUDE_CONFIG_DIR', 'KINFER_API_KEY'):
        monkeypatch.delenv(var, raising=False)
