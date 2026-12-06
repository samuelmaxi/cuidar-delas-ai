from functools import lru_cache
from typing import Literal

from cuidar_delas.core.config import get_settings
from cuidar_delas.ml.base import ClassificadorClinico
from cuidar_delas.ml.mama import criar_classificador_mama
from cuidar_delas.ml.sop import criar_classificador_sop

_FABRICAS = {"mama": criar_classificador_mama, "sop": criar_classificador_sop}


@lru_cache
def get_classificador(fluxo: Literal["mama", "sop"]) -> ClassificadorClinico:
    return _FABRICAS[fluxo](get_settings().models_dir)
