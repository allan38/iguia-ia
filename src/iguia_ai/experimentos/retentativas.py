"""Retentativas explicitas por etapa, com espera e auditoria das falhas tecnicas."""

import errno
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from time import perf_counter, sleep


CODIGOS_HTTP_TRANSITORIOS = frozenset((408, 429, 500, 502, 503, 504))
ERROS_REDE_TRANSITORIOS = frozenset(
    getattr(errno, nome) for nome in (
        "ECONNRESET", "ECONNABORTED", "ECONNREFUSED", "ETIMEDOUT",
        "EHOSTUNREACH", "ENETUNREACH", "ENETDOWN", "EPIPE", "ENOTCONN",
    ) if hasattr(errno, nome)
) | frozenset((10050, 10051, 10053, 10054, 10057, 10060, 10061, 10065))


@dataclass(frozen=True)
class PoliticaRetentativas:
    limite_tentativas: int = 0
    espera_inicial_segundos: float = 30.0
    espera_maxima_segundos: float = 300.0

    def __post_init__(self):
        if (
            not isinstance(self.limite_tentativas, int)
            or isinstance(self.limite_tentativas, bool)
            or self.limite_tentativas < 0
        ):
            raise ValueError("limite_tentativas deve ser inteiro nao negativo; zero significa sem limite.")
        for campo in ("espera_inicial_segundos", "espera_maxima_segundos"):
            valor = getattr(self, campo)
            if (
                not isinstance(valor, (int, float)) or isinstance(valor, bool)
                or not isfinite(valor) or valor <= 0
            ):
                raise ValueError(f"{campo} deve ser um numero positivo e finito.")
        if self.espera_maxima_segundos < self.espera_inicial_segundos:
            raise ValueError("A espera maxima nao pode ser menor que a espera inicial.")


def _causas(erro):
    causas, visitados = [], set()
    while erro is not None and id(erro) not in visitados:
        causas.append(erro)
        visitados.add(id(erro))
        erro = erro.__cause__
    return causas


def _estados_sql(erro):
    # O driver fica no contexto privado de OSError(... ) from None. Apenas seu
    # codigo estruturado e lido: mensagens internas nao entram na auditoria.
    visitados = set()
    while erro is not None and id(erro) not in visitados:
        visitados.add(id(erro))
        codigo = getattr(erro, "sqlstate", None)
        if isinstance(codigo, str) and len(codigo) == 5 and codigo.isalnum():
            yield codigo
        erro = erro.__cause__ if erro.__cause__ is not None else erro.__context__


def _classificar_erro(erro, etapa):
    causas = _causas(erro)
    codigo_http = next((
        codigo for causa in causas
        if isinstance(codigo := getattr(causa, "codigo_http", None), int)
        and not isinstance(codigo, bool) and 100 <= codigo <= 599
    ), None)
    espera_recomendada = max((
        float(valor) for causa in causas
        if isinstance(valor := getattr(causa, "espera_recomendada_segundos", None), (int, float))
        and not isinstance(valor, bool) and isfinite(valor) and valor >= 0
    ), default=0.0)
    categoria = next((
        valor for causa in causas
        if (valor := getattr(causa, "categoria", None)) in ("timeout", "conexao", "llm", "integridade")
    ), None)
    if etapa.startswith(("validacao", "integridade", "preparacao")):
        repetivel = False
    elif codigo_http is not None:
        repetivel = codigo_http in CODIGOS_HTTP_TRANSITORIOS
        categoria = categoria or ("timeout" if codigo_http in (408, 504) else "llm")
    elif any(isinstance(causa, ValueError) for causa in causas) or categoria == "integridade":
        repetivel = False
    else:
        timeout = any(isinstance(causa, TimeoutError) for causa in causas)
        conexao = any(
            isinstance(causa, ConnectionError)
            or isinstance(causa, OSError) and (
                getattr(causa, "errno", None) in ERROS_REDE_TRANSITORIOS
                or getattr(causa, "winerror", None) in ERROS_REDE_TRANSITORIOS
            ) for causa in causas
        )
        sql_transitorio = any(codigo[:2] in ("08", "40", "53") for codigo in _estados_sql(erro))
        repetivel = timeout or conexao or sql_transitorio or categoria in ("timeout", "conexao")
        categoria = categoria or ("timeout" if timeout else "conexao" if conexao or sql_transitorio else "recuperacao")
    return repetivel, categoria or "recuperacao", codigo_http, espera_recomendada


def executar_etapa_com_retentativas(
    operacao, *, etapa, registro, politica=None, ao_registrar=None, verificar_insumos=None,
):
    """Repete falhas transitorias da etapa; resultados de relevancia nao decidem repetir.

    A operacao usa o mesmo registro, de modo que todas as chamadas e os consumos
    continuam disponiveis. A etapa seguinte so comeca depois de sua conclusao.
    Falhas no checkpoint ou na verificacao dos insumos nunca sao repetidas aqui.
    """
    if politica is None:
        return operacao()
    if not isinstance(politica, PoliticaRetentativas):
        raise ValueError("A politica deve ser uma PoliticaRetentativas validada.")
    if not isinstance(etapa, str) or not etapa.strip():
        raise ValueError("A etapa deve ser um texto nao vazio.")
    configuracao = asdict(politica)
    auditoria = registro.setdefault("retentativas", {
        "politica": configuracao,
        "quantidade_repeticoes": 0,
        "espera_total_ms": 0.0,
        "tentativas": [],
    })
    if auditoria["politica"] != configuracao:
        raise ValueError("Uma entrada nao pode misturar politicas de retentativas.")

    def registrar_evento(numero, inicio, inicio_chamadas, status, *, erro=None, repetir=False, espera=0.0):
        _, categoria, codigo_http, _ = _classificar_erro(erro, etapa) if erro is not None else (False, None, None, 0.0)
        evento = {
            "case_id": registro.get("case_id"), "run_id": registro.get("run_id"),
            "rodada_id": registro.get("rodada_id"), "etapa": etapa, "numero": numero,
            "executado_em_utc": datetime.now(timezone.utc).isoformat(),
            "status": status, "errors": [str(erro)] if erro is not None else [],
            "categoria": categoria, "codigo_http": codigo_http,
            "latencia_ms": (perf_counter() - inicio) * 1000,
            "espera_programada_segundos": espera, "repetir": repetir,
            "chamadas_llm": deepcopy(registro.get("chamadas_llm", [])[inicio_chamadas:]),
        }
        auditoria["tentativas"].append(evento)
        if ao_registrar is not None:
            ao_registrar(deepcopy(evento))

    numero, espera_progressiva = 1, float(politica.espera_inicial_segundos)
    while True:
        if verificar_insumos is not None:
            verificar_insumos()
        if numero > 1:
            auditoria["quantidade_repeticoes"] += 1
        inicio_chamadas = len(registro.get("chamadas_llm", []))
        inicio = perf_counter()
        try:
            resultado = operacao()
        except KeyboardInterrupt as erro:
            registrar_evento(numero, inicio, inicio_chamadas, "interrompido", erro=erro)
            raise
        except (OSError, ValueError, RuntimeError) as erro:
            repetivel, _, _, espera_recomendada = _classificar_erro(erro, etapa)
            repetir = repetivel and (politica.limite_tentativas == 0 or numero < politica.limite_tentativas)
            espera = max(espera_progressiva, espera_recomendada) if repetir else 0.0
            registrar_evento(
                numero, inicio, inicio_chamadas, "erro", erro=erro, repetir=repetir, espera=espera,
            )
            if not repetir:
                raise
            print(
                f"{registro.get('case_id', 'entrada')} / {etapa}: tentativa {numero} falhou; "
                f"nova tentativa em {espera:g} segundos. Ctrl+C interrompe a execucao.",
                flush=True,
            )
            inicio_espera = perf_counter()
            try:
                sleep(espera)
            finally:
                auditoria["espera_total_ms"] += (perf_counter() - inicio_espera) * 1000
            if verificar_insumos is not None:
                verificar_insumos()
            espera_progressiva = min(float(politica.espera_maxima_segundos), espera_progressiva * 2)
            numero += 1
        else:
            registrar_evento(numero, inicio, inicio_chamadas, "sucesso")
            return resultado
