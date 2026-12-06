from cuidar_delas.api.v1.schemas import modelo_dados, modelo_requisicao
from cuidar_delas.ml.mama import FEATURES_MAMA

DadosMama = modelo_dados("DadosMama", FEATURES_MAMA)
RequisicaoMama = modelo_requisicao("RequisicaoMama", DadosMama)
