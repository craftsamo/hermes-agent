"""A home whose config.yaml links OUTSIDE Hermes state (into a dotfiles checkout) keeps its link.

Publication and its rollback write through such a link to the file it resolves to. A link that stays inside
Hermes state (one home's config.yaml pointing at another's) is replaced instead, so every home keeps its own
selection; ``test_eviction_keeps_linked_homes_independent`` pins that case.
"""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

ORIGINAL = b"plugins:\n  enabled: [feishu]\n  disabled: []\nmodel: m\n"


@pytest.fixture
def linked(tmp_path, monkeypatch):
    """A home whose config.yaml links into ``dotfiles/`` beside it; returns ``(home, repo, tracked)``."""
    from pm import paths

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    tracked = tmp_path / "dotfiles" / "config.yaml"
    tracked.parent.mkdir()
    tracked.write_bytes(ORIGINAL)
    (home / "config.yaml").symlink_to(tracked)
    return home, repo, tracked


def _tree(root: Path, name: str) -> Path:
    tree = root / "plugins" / name
    tree.mkdir(parents=True)
    return tree


def _evict(*trees: Path):
    from pm.plugin_eviction import PluginEviction

    return PluginEviction([(tree.parent, tree.name, tree) for tree in trees],
                          {tree.resolve(): "cannot build" for tree in trees})


def _doc(path: Path) -> dict:
    from hermes_yaml import safe_load

    return safe_load(path.read_bytes())


def test_selection_writes_through_an_external_link(linked):
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from pm.publication import PluginSelection

    home, repo, tracked = linked
    with runtime_lock(repo):
        PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []}).publish(repo)
        finish_publication(repo)
    assert (home / "config.yaml").is_symlink()
    assert Path(os.readlink(home / "config.yaml")) == tracked
    assert _doc(tracked)["plugins"]["enabled"] == ["feishu", "qqbot"]
    assert _doc(tracked)["model"] == "m"


def test_eviction_writes_through_an_external_link(linked):
    from hermes_cli.runtime_state import finish_publication, runtime_lock

    home, repo, tracked = linked
    with runtime_lock(repo):
        _evict(_tree(home, "feishu")).publish(repo)
        finish_publication(repo)
    assert (home / "config.yaml").is_symlink()
    doc = _doc(tracked)
    assert doc["plugins"]["disabled"] == ["feishu"]
    assert doc["plugins"]["enabled"] == []


def test_selection_refuses_a_dangling_external_link(linked):
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import install_state_dir
    from pm.publication import PluginSelection

    home, repo, tracked = linked
    tracked.unlink()
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": [],
                                  "created_config": {"_config_version": 1}})
        with pytest.raises(ValueError, match="dangling symlink"):
            change.publish(repo)
    assert (home / "config.yaml").is_symlink()
    assert not tracked.exists()
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_eviction_refuses_a_dangling_external_link(linked):
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    tracked.unlink()
    with runtime_lock(repo):
        change = _evict(_tree(home, "feishu"))
        with pytest.raises(ValueError, match="dangling symlink"):
            change.publish(repo)
    assert (home / "config.yaml").is_symlink()
    assert not tracked.exists()
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_rollback_restores_the_external_target_and_keeps_the_link(linked):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    with runtime_lock(repo):
        _evict(_tree(home, "feishu")).publish(repo)
        assert tracked.read_bytes() != ORIGINAL
        recover_publication(repo)
    assert (home / "config.yaml").is_symlink()
    assert tracked.read_bytes() == ORIGINAL
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_a_failed_batch_restores_the_external_target_it_already_wrote(linked, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication
    from pm.environments import install_state_dir

    home, repo, first = linked
    second = first.with_name("work.yaml")
    second.write_bytes(ORIGINAL)
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").symlink_to(second)
    theirs = b"plugins: {enabled: [other]}\n"
    write = publication.durable_write_bytes

    def conflict_after_first(path, data):
        write(path, data)
        if path == first:
            second.write_bytes(theirs)

    monkeypatch.setattr(publication, "durable_write_bytes", conflict_after_first)
    with runtime_lock(repo):
        change = _evict(_tree(home, "feishu"), _tree(work, "feishu"))
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
    assert (home / "config.yaml").is_symlink() and (work / "config.yaml").is_symlink()
    assert first.read_bytes() == ORIGINAL
    assert second.read_bytes() == theirs
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_two_homes_linking_one_external_file_are_refused(linked):
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").symlink_to(tracked)
    with runtime_lock(repo):
        change = _evict(_tree(home, "feishu"), _tree(work, "qqbot"))
        with pytest.raises(ValueError, match="both link to"):
            change.publish(repo)
    assert tracked.read_bytes() == ORIGINAL
    assert (home / "config.yaml").is_symlink() and (work / "config.yaml").is_symlink()
    assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.parametrize("other", [ORIGINAL, b"model: unrelated\n"], ids=["same-bytes", "other-bytes"])
def test_recovery_refuses_a_link_that_moved_since_publication(linked, other):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    moved = tracked.with_name("moved.yaml")
    moved.write_bytes(other)
    with runtime_lock(repo):
        _evict(_tree(home, "feishu")).publish(repo)
        published = tracked.read_bytes()
        (home / "config.yaml").unlink()
        (home / "config.yaml").symlink_to(moved)
        with pytest.raises(RuntimeError, match="no longer links"):
            recover_publication(repo)
    assert moved.read_bytes() == other
    assert tracked.read_bytes() == published
    assert (install_state_dir(repo) / "publication.json").exists()


def test_recovery_refuses_a_journal_target_inside_hermes_state(linked):
    import base64
    import hashlib
    import json

    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import install_state_dir

    home, repo, _tracked = linked
    inside = home / "other.yaml"
    inside.write_bytes(b"untouched")
    state = install_state_dir(repo)
    state.mkdir(parents=True)
    (state / "publication.json").write_text(json.dumps({
        "config": str(home / "config.yaml"), "target": str(inside), "facts_before": None,
        "previous": base64.b64encode(b"x").decode(), "config_after": hashlib.sha256(b"y").hexdigest(),
    }))
    with runtime_lock(repo), pytest.raises(RuntimeError, match="inside Hermes state"):
        recover_publication(repo)
    assert inside.read_bytes() == b"untouched"


@pytest.mark.parametrize("via", ["direct", "chain", "through-home"])
def test_a_selection_for_one_home_is_refused_when_an_unedited_home_links_the_same_file(linked, via):
    """``through-home``: ``work -> default -> external``, so publishing ``default`` writes ``work``'s bytes."""
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    alias = tracked.with_name("alias.yaml")
    alias.symlink_to(tracked)
    (work / "config.yaml").symlink_to({"direct": tracked, "chain": alias, "through-home": home / "config.yaml"}[via])
    with runtime_lock(repo):
        change = _evict(_tree(home, "feishu"))
        with pytest.raises(ValueError, match="both link to"):
            change.publish(repo)
    assert tracked.read_bytes() == ORIGINAL
    assert (home / "config.yaml").is_symlink() and (work / "config.yaml").is_symlink()
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_a_link_repointed_before_its_write_is_not_written_through(linked, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication
    from pm.environments import install_state_dir

    home, repo, first = linked
    second = first.with_name("work.yaml")
    moved = first.with_name("moved.yaml")
    second.write_bytes(ORIGINAL)
    moved.write_bytes(ORIGINAL)  # the same bytes: only the link check can notice
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").symlink_to(second)
    write = publication.durable_write_bytes

    def repoint_after_first(path, data):
        write(path, data)
        if path == first:
            (work / "config.yaml").unlink()
            (work / "config.yaml").symlink_to(moved)

    monkeypatch.setattr(publication, "durable_write_bytes", repoint_after_first)
    with runtime_lock(repo):
        change = _evict(_tree(home, "feishu"), _tree(work, "feishu"))
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
    assert first.read_bytes() == ORIGINAL
    assert second.read_bytes() == ORIGINAL
    assert moved.read_bytes() == ORIGINAL
    assert (work / "config.yaml").is_symlink() and (home / "config.yaml").is_symlink()
    assert not (install_state_dir(repo) / "publication.json").exists()


def _journal(repo, row: dict) -> Path:
    import json

    from pm.environments import install_state_dir

    state = install_state_dir(repo)
    state.mkdir(parents=True, exist_ok=True)
    path = state / "publication.json"
    path.write_text(json.dumps(row), encoding="utf-8")
    return path


def _legacy_row(config: Path, previous: bytes, after: bytes) -> dict:
    import base64
    import hashlib

    return {"config": str(config), "previous": base64.b64encode(previous).decode(), "facts_before": None,
            "config_after": hashlib.sha256(after).hexdigest()}


def test_recovery_refuses_a_legacy_entry_for_a_symlink(linked):
    """An entry with no target and no mode cannot say whether its link was written through or replaced."""
    from hermes_cli.runtime_state import recover_publication, runtime_lock

    home, repo, tracked = linked
    tracked.write_bytes(b"model: published\n")
    journal = _journal(repo, _legacy_row(home / "config.yaml", ORIGINAL, b"model: published\n"))
    with runtime_lock(repo), pytest.raises(RuntimeError, match="ambiguous legacy journal"):
        recover_publication(repo)
    assert (home / "config.yaml").is_symlink()
    assert tracked.read_bytes() == b"model: published\n"
    assert journal.exists()


def test_recovery_clears_a_legacy_entry_for_a_symlink_that_was_never_written(linked):
    """Stopped after journaling, before the write: nothing to undo, so nothing is ambiguous."""
    from hermes_cli.runtime_state import recover_publication, runtime_lock

    home, repo, tracked = linked
    journal = _journal(repo, _legacy_row(home / "config.yaml", ORIGINAL, b"model: published\n"))
    with runtime_lock(repo):
        recover_publication(repo)
    assert (home / "config.yaml").is_symlink()
    assert tracked.read_bytes() == ORIGINAL
    assert not journal.exists()


def test_recovery_rolls_a_legacy_entry_for_a_plain_config_back_in_place(linked):
    from hermes_cli.runtime_state import recover_publication, runtime_lock

    home, repo, _tracked = linked
    (home / "config.yaml").unlink()
    (home / "config.yaml").write_bytes(b"model: published\n")
    journal = _journal(repo, _legacy_row(home / "config.yaml", ORIGINAL, b"model: published\n"))
    with runtime_lock(repo):
        recover_publication(repo)
    assert (home / "config.yaml").read_bytes() == ORIGINAL
    assert not journal.exists()


def _plain_home(home: Path) -> None:
    (home / "config.yaml").unlink()
    (home / "config.yaml").write_bytes(ORIGINAL)


def test_a_plain_config_is_journaled_in_place_and_rolls_back_as_upstream(linked):
    import json

    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import install_state_dir

    home, repo, _tracked = linked
    _plain_home(home)
    journal = install_state_dir(repo) / "publication.json"
    with runtime_lock(repo):
        _evict(_tree(home, "feishu")).publish(repo)
        assert json.loads(journal.read_text(encoding="utf-8-sig"))["mode"] == "in_place"
        assert (home / "config.yaml").read_bytes() != ORIGINAL
        recover_publication(repo)
    assert not (home / "config.yaml").is_symlink()
    assert (home / "config.yaml").read_bytes() == ORIGINAL
    assert not journal.exists()


def test_recovery_refuses_a_plain_config_that_became_a_symlink_after_journaling(linked):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    _plain_home(home)
    with runtime_lock(repo):
        _evict(_tree(home, "feishu")).publish(repo)
        published = (home / "config.yaml").read_bytes()
        tracked.write_bytes(published)
        (home / "config.yaml").unlink()
        (home / "config.yaml").symlink_to(tracked)
        with pytest.raises(RuntimeError, match="is a symlink now"):
            recover_publication(repo)
    assert tracked.read_bytes() == published
    assert (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.parametrize("settled", ["committed", "facts-changed"])
def test_a_journal_that_needs_no_rollback_is_cleared_without_reading_a_config(linked, monkeypatch, settled):
    """Whether to roll back comes first: a dangling or shared link cannot block clearing a settled journal."""
    import base64
    import hashlib

    from hermes_cli import runtime_state
    from hermes_cli.runtime_state import recover_publication, runtime_lock

    home, repo, tracked = linked
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").symlink_to(tracked)
    row = {"config": str(home / "config.yaml"), "target": str(tracked), "facts_before": None,
           "previous": base64.b64encode(ORIGINAL).decode(), "config_after": hashlib.sha256(b"y").hexdigest()}
    if settled == "committed":
        row["committed"] = True
    else:
        row["facts_before"] = "0" * 64  # the runtime facts moved on: the publication took effect
    tracked.unlink()  # dangling now
    journal = _journal(repo, row)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a settled journal must not read or write a config")

    monkeypatch.setattr(runtime_state, "external_link_target", forbidden)
    monkeypatch.setattr(runtime_state, "_atomic_bytes", forbidden)
    with runtime_lock(repo):
        recover_publication(repo)
    assert not journal.exists()
    assert not tracked.exists()


def test_an_interrupted_replacement_of_a_chained_link_recovers(linked, monkeypatch):
    """``work -> default -> external`` is replaced, not written through; a crash after the journal and
    before the first config write must leave every file and link as it was."""
    import json

    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm import publication
    from pm.environments import install_state_dir

    home, repo, tracked = linked
    work = home / "profiles" / "work"
    tree = _tree(work, "feishu")
    (work / "config.yaml").symlink_to(home / "config.yaml")
    write = publication.durable_write_bytes
    journal = install_state_dir(repo) / "publication.json"

    def crash_before_config_writes(path, data):
        if path == journal:
            return write(path, data)
        raise KeyboardInterrupt("crash")

    monkeypatch.setattr(publication, "durable_write_bytes", crash_before_config_writes)
    with runtime_lock(repo):
        with pytest.raises(KeyboardInterrupt):
            _evict(tree).publish(repo)
        row = json.loads(journal.read_text(encoding="utf-8-sig"))
        assert row["mode"] == "replace" and "target" not in row
        recover_publication(repo)
    assert (work / "config.yaml").is_symlink() and (home / "config.yaml").is_symlink()
    assert tracked.read_bytes() == ORIGINAL
    assert not journal.exists()


def test_recovery_refuses_an_entry_that_names_no_target_when_its_home_is_outside_hermes_state(linked, tmp_path):
    from hermes_cli.runtime_state import recover_publication, runtime_lock

    _home, repo, tracked = linked
    stray = tmp_path / "elsewhere" / "config.yaml"
    stray.parent.mkdir()
    stray.symlink_to(tracked)
    tracked.write_bytes(b"model: published\n")
    journal = _journal(repo, _legacy_row(stray, ORIGINAL, b"model: published\n"))
    with runtime_lock(repo), pytest.raises(RuntimeError, match="outside Hermes state"):
        recover_publication(repo)
    assert tracked.read_bytes() == b"model: published\n"
    assert journal.exists()


@pytest.mark.parametrize("through_external", [False, True], ids=["link-to-home", "link-through-home"])
def test_a_link_between_homes_is_replaced_not_written_through(linked, tmp_path, through_external):
    from hermes_cli.runtime_state import finish_publication, runtime_lock

    home, repo, tracked = linked
    default = home / "config.yaml"
    if not through_external:
        default.unlink()
        default.write_bytes(ORIGINAL)
    work = home / "profiles" / "work"
    tree = _tree(work, "feishu")
    (work / "config.yaml").symlink_to(default)
    with runtime_lock(repo):
        _evict(tree).publish(repo)
        finish_publication(repo)
    # The profile's own selection lands in its own file; the default home's file is untouched.
    assert not (work / "config.yaml").is_symlink()
    assert _doc(work / "config.yaml")["plugins"]["disabled"] == ["feishu"]
    assert default.is_symlink() is through_external
    assert default.read_bytes() == ORIGINAL
    assert tracked.read_bytes() == ORIGINAL


def test_a_link_cycle_is_refused(tmp_path):
    from pm.filesystem import external_link_target

    first, second = tmp_path / "a.yaml", tmp_path / "b.yaml"
    first.symlink_to(second)
    second.symlink_to(first)
    with pytest.raises(ValueError, match="cycle"):
        external_link_target(first, tmp_path / "state")
