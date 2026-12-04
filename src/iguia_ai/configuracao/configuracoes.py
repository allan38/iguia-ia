from dataclasses import dataclass


@dataclass
class Configuracoes:
    nome_aplicacao: str = "IGuia AI"
    ambiente: str = "desenvolvimento"


configuracoes = Configuracoes()
