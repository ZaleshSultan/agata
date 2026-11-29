"""Bundle only runtime source from the standalone Agata OSINT checkout."""

from pathlib import Path
import sys
import tarfile


PORTABLE_SOURCES = ("sherlock_lookup.py", "aliens_lookup.py", "starred_sources.py", "source_targets.py")


def bundle(checkout, destination):
    here = Path(__file__).resolve().parent
    portable = here.parents[1] / "osint"
    inputs = [checkout / item for item in ("pyproject.toml", "constraints.txt", "alembic.ini")]
    inputs.extend(sorted((checkout / "app").rglob("*.py")))
    inputs.extend(sorted((checkout / "migrations").rglob("*.py")))
    if not (checkout / "app/collectors/public.py").is_file():
        raise ValueError("Expected the standalone Agata OSINT project.")
    with tarfile.open(destination, "w:gz") as archive:
        for path in inputs:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Invalid source file")
            archive.add(path, arcname="upstream/" + path.relative_to(checkout).as_posix(), recursive=False)
        for name in ("Dockerfile", "compose.yml", "github_api.py", "provision.py", "issue-tls.sh"):
            archive.add(here / name, arcname=name, recursive=False)
        for name in PORTABLE_SOURCES:
            path = portable / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing collector source: {name}")
            archive.add(path, arcname="collectors/" + name, recursive=False)


if __name__ == "__main__":
    bundle(Path(sys.argv[1]), Path(sys.argv[2]))
