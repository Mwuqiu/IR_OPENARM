"""统一资源定位：配置、日志与包内静态数据。

配置目录搜索顺序：
1. $IR_OPENARM_HOME（显式覆盖；Jetson/部署环境用）
2. 仓库 ./config（开发默认；仓库根 = 从本文件向上找到含 pyproject.toml 的目录）
3. ~/.config/ir_openarm
4. cwd/config

日志目录：$IR_OPENARM_LOG_DIR → 仓库 ./logs → ~/.local/state/ir_openarm/logs

包内静态数据（MJCF 模型等）经 importlib.resources 定位；
$IR_OPENARM_HOME 下的同名文件优先（允许部署环境覆盖模型）。
"""
import os
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

ENV_HOME = 'IR_OPENARM_HOME'
ENV_LOG_DIR = 'IR_OPENARM_LOG_DIR'


@lru_cache
def repo_root():
    """仓库根（含 pyproject.toml 的最近祖先目录）；纯安装环境下为 None。"""
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / 'pyproject.toml').exists():
            return parent
    return None


def config_dir():
    home = os.environ.get(ENV_HOME)
    if home:
        return Path(home)
    root = repo_root()
    if root and (root / 'config').is_dir():
        return root / 'config'
    user = Path.home() / '.config' / 'ir_openarm'
    if user.is_dir():
        return user
    return Path.cwd() / 'config'


def logs_dir():
    env = os.environ.get(ENV_LOG_DIR)
    if env:
        return Path(env)
    root = repo_root()
    if root and (root / '.git').exists():
        return root / 'logs'
    return Path.home() / '.local' / 'state' / 'ir_openarm' / 'logs'


def data_path(*parts):
    """包内静态数据路径；$IR_OPENARM_HOME/data/ 下的同名文件优先。"""
    home = os.environ.get(ENV_HOME)
    if home:
        override = Path(home) / 'data'
        candidate = override.joinpath(*parts)
        if candidate.exists():
            return candidate
    return files('ir_openarm').joinpath('data', *parts)


def mjcf_model(side):
    """重力/动力学用单臂 MJCF：$IR_OPENARM_HOME/mjcf 覆盖 → 包内数据。"""
    name = f'openarm_v2_{side}.xml'
    home = os.environ.get(ENV_HOME)
    if home:
        override = Path(home) / 'mjcf' / name
        if override.exists():
            return override
    return data_path('mjcf', name)


def sim_dir():
    """仓库内 sim/ 目录（开发工具场景）；纯安装环境为 None。"""
    root = repo_root()
    if root and (root / 'sim').is_dir():
        return root / 'sim'
    return None
