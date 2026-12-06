from cuidar_delas.api.analise import criar_router_analise
from cuidar_delas.api.v1.mama.schemas import RequisicaoMama
from cuidar_delas.ml.mama import EXEMPLOS_MAMA, FEATURES_MAMA

router = criar_router_analise("mama", FEATURES_MAMA, EXEMPLOS_MAMA, RequisicaoMama)
