"""Locate a font that can render Chinese, on macOS and common Linux distributions."""
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

CJK_FONT_CANDIDATES = (
    # macOS
    '/System/Library/Fonts/Hiragino Sans GB.ttc',
    '/System/Library/Fonts/STHeiti Medium.ttc',
    '/System/Library/Fonts/STHeiti Light.ttc',
    # Debian / Ubuntu (fonts-noto-cjk, fonts-wqy-*)
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',
    '/usr/share/fonts/opentype/noto-cjk/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    # Fedora / Arch
    '/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/wenquany/wqy-microhei/wqy-microhei.ttc',
)


@lru_cache(maxsize=1)
def find_cjk_font():
    """Path to a Chinese-capable font, or None (callers then fall back to
    PIL's default font, which renders Chinese as boxes)."""
    for path in CJK_FONT_CANDIDATES:
        if Path(path).exists():
            return path
    if shutil.which('fc-match'):
        try:
            result = subprocess.run(['fc-match', '-f', '%{file}', ':lang=zh'],
                                    capture_output=True, text=True, timeout=3)
            path = result.stdout.strip()
            if result.returncode == 0 and path and Path(path).exists():
                return path
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None
