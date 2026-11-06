"""Process-local compatibility for the user's existing Ray 1.8 environment."""
import os
from pathlib import Path


def apply():
    try:
        import pydantic.fields
    except ImportError:
        return
    if not hasattr(pydantic.fields,'ModelField'):
        # Ray 1.8 registers the v1 Cython field serializer unconditionally.
        # Pydantic 2 bundles the v1 compatibility type; expose that exact type.
        from pydantic.v1.fields import ModelField
        pydantic.fields.ModelField=ModelField


def prepare_subprocesses():
    apply()
    startup=str(Path(__file__).with_name('compat_startup'))
    paths=os.environ.get('PYTHONPATH','').split(os.pathsep)
    if startup not in paths:os.environ['PYTHONPATH']=os.pathsep.join([startup]+[x for x in paths if x])
