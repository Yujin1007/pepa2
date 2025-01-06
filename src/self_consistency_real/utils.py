def delete_checkpoints(dir):
    if dir.exists() and dir.is_dir():
        for file in dir.glob("ckpt*"):
            if file.is_file():
                file.unlink()

        for file in dir.glob("history*"):
            if file.is_file():
                file.unlink()

    file = dir / "checkpoint"
    if file.is_file():
        file.unlink()

    return None
