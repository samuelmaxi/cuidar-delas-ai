from functools import lru_cache
from typing import Literal

from cuidar_delas.core.config import get_settings
from cuidar_delas.ml.base import ClassificadorClinico
from cuidar_delas.ml.dmg import criar_classificador_dmg
from cuidar_delas.ml.sop import criar_classificador_sop

_FABRICAS = {"dmg": criar_classificador_dmg, "sop": criar_classificador_sop}


@lru_cache
def get_classificador(fluxo: Literal["dmg", "sop"]) -> ClassificadorClinico:
    return _FABRICAS[fluxo](get_settings().models_dir)
