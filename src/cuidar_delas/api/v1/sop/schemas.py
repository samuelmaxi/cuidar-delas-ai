from cuidar_delas.api.v1.schemas import modelo_dados, modelo_requisicao
from cuidar_delas.ml.sop import FEATURES_SOP

DadosSop = modelo_dados("DadosSop", FEATURES_SOP)
RequisicaoSop = modelo_requisicao("RequisicaoSop", DadosSop)
