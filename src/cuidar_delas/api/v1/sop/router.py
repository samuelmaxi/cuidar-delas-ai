from cuidar_delas.api.analise import criar_router_analise
from cuidar_delas.api.v1.sop.schemas import RequisicaoSop
from cuidar_delas.ml.sop import EXEMPLOS_SOP, FEATURES_SOP

router = criar_router_analise("sop", FEATURES_SOP, EXEMPLOS_SOP, RequisicaoSop)
