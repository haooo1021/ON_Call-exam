from app.config import settings
from app.schemas import ReadFileArgs


def readFile(fname: str) -> str:
    args = ReadFileArgs(fname=fname)
    path = (settings.data_path / args.fname).resolve()
    data_root = settings.data_path.resolve()
    if data_root not in path.parents and path != data_root:
        raise PermissionError("readFile can only read files under data/")
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(args.fname)
    return path.read_text(encoding="utf-8")
