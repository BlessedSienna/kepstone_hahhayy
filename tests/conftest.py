import pytest

from tools.synthetic_watch import WatchParams, write_video


@pytest.fixture(scope="session")
def make_clip(tmp_path_factory):
    """Tulis video sintetis sekali per kombinasi parameter."""
    folder = tmp_path_factory.mktemp("clips")
    cache = {}

    def make(**kwargs):
        params = WatchParams(**kwargs)
        if params not in cache:
            cache[params] = write_video(folder / f"clip{len(cache)}.mp4", params)
        return cache[params], params

    return make
