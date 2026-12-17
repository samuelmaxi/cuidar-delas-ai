from cuidar_delas.api.analise import criar_router_analise
from cuidar_delas.api.v1.dmg.schemas import RequisicaoDmg
from cuidar_delas.ml.dmg import EXEMPLOS_DMG, FEATURES_DMG

router = criar_router_analise("dmg", FEATURES_DMG, EXEMPLOS_DMG, RequisicaoDmg)
