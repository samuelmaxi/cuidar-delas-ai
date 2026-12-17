from cuidar_delas.api.v1.schemas import modelo_dados, modelo_requisicao
from cuidar_delas.ml.dmg import FEATURES_DMG

DadosDmg = modelo_dados("DadosDmg", FEATURES_DMG)
RequisicaoDmg = modelo_requisicao("RequisicaoDmg", DadosDmg)
