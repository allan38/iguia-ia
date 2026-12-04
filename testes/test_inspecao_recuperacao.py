"""Inspeção offline de consultas, hipóteses e resultados sem novas operações de IA."""

import hashlib
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos import executar_recuperacao, inspecionar_recuperacao


def registro_inspecao(arquitetura="A1", identificador="caso_0001"):
    consulta = "Consulta literal com acentuação.\n\nConteúdo:  sem normalizar  "
    hipotese = "Hipótese literal normativa.\nCom outra linha.  "
    registro = {
        "versao_registro": 3,
        "case_id": identificador,
        "run_id": "execucao-ficticia",
        "arquitetura": arquitetura,
        "solicitacao": {
            "caderno": {"titulo": "Caderno exemplo", "especie_ig": "IP", "produto_servico": "Café"},
            "secao": {"titulo": "Nome protegido", "conteudo": "  Conteúdo original.\n", "requisitos_normativos": ["NOME_GEOGRAFICO"]},
        },
        "consulta_recuperacao": consulta,
        "hipotese_hyde": hipotese if arquitetura == "A2" else None,
        "texto_efetivo_busca": hipotese if arquitetura == "A2" else consulta,
        "reference_context_ids": ["fonte::esperado"],
        "retrieved_context_ids": ["fonte::encontrado"],
        "resultados": [{
            "rank": 1, "id_chunk": "fonte::encontrado", "similaridade": 0.567,
            "fonte": "Fonte documental", "pagina_inicio": 3, "pagina_fim": 4,
            "conteudo": "Texto literal do chunk.\n", "texto_recuperacao": "Contexto explícito.\nTexto literal do chunk.\n",
            "fragmentos": [{"numero_pagina": 3, "texto": "Texto literal do chunk.\n"}],
        }],
        "metricas": {"precision_5": 0.0, "recall_5": 0.0},
        "status": "sucesso", "errors": [],
        "llm_calls": int(arquitetura == "A2"),
        "retrieval_calls": 1,
        "registro_reutilizado": False,
        "hipotese_reutilizada": False,
        "latencias": {"hyde_ms": 2.0 if arquitetura == "A2" else None, "total_ms": 3.0},
        "chamadas_llm": [],
        "proveniencia": {"versao_corpus": "corpus_original_v1"},
    }
    if arquitetura == "A2":
        registro["chamadas_llm"] = [{
            "finalidade": "hipotese_hyde", "status": "sucesso", "errors": [],
            "prompt": {"finalidade": "hipotese_hyde", "versao": "1", "instrucoes": "Instruções literais.\n", "entrada": consulta},
            "resposta": hipotese, "modelo": "modelo-ficticio",
            "parametros_geracao": {"temperatura": 0.0, "limite_tokens_saida": 1024},
            "tokens_entrada": 10, "tokens_saida": 20, "tokens_pensamento": None, "tokens_total": 30,
        }]
    return registro


def extrair_dados_html(html):
    trecho = re.search(r'<script\b[^>]*\bid=[\"\']dados-inspecao[\"\'][^>]*>(.*?)</script>', html, re.DOTALL)
    if trecho is None:
        raise AssertionError("O HTML deve incorporar os dados JSON para inspeção offline.")
    return json.loads(trecho.group(1))


class TestesPreparacaoInspecaoRecuperacao(unittest.TestCase):
    def test_a1_preserva_consulta_texto_busca_gabarito_e_metricas_sem_mutar_origem(self):
        registro = registro_inspecao()
        registro["metricas"]["recall_5"] = 0.777  # A inspeção não recalcula notas gravadas.
        original = deepcopy(registro)
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "origem.jsonl")[0]
        self.assertEqual(registro, original)
        for campo in ("case_id", "consulta_recuperacao", "texto_efetivo_busca", "metricas", "reference_context_ids"):
            self.assertEqual(normalizado[campo], registro[campo])
        self.assertEqual(len(normalizado["resultados"]), len(registro["resultados"]))
        for resultado, esperado in zip(normalizado["resultados"], registro["resultados"], strict=True):
            self.assertEqual({campo: resultado[campo] for campo in esperado}, esperado)
        self.assertEqual(normalizado["arquitetura"], "A1")
        self.assertEqual(normalizado["origem_arquivo"], "origem.jsonl")
        self.assertIsNone(normalizado["prompt_hyde"])
        self.assertEqual(normalizado["origem_prompt"], "nao_registrado")
        normalizado["resultados"][0]["conteudo"] = "Alteração apenas na visualização."
        self.assertEqual(registro, original)

    def test_a2_expoe_prompt_literal_resposta_e_hipotese_sem_reconstrucao(self):
        registro = registro_inspecao("A2")
        registro["chamadas_llm"][0]["prompt"]["instrucoes"] = "Instrução histórica diferente da atual.\n"
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "a2.jsonl")[0]
        self.assertEqual(normalizado["prompt_hyde"], registro["chamadas_llm"][0]["prompt"])
        self.assertEqual(normalizado["resposta_hyde"], registro["chamadas_llm"][0]["resposta"])
        self.assertEqual(normalizado["hipotese_hyde"], registro["hipotese_hyde"])
        self.assertEqual(normalizado["texto_efetivo_busca"], registro["hipotese_hyde"])
        self.assertEqual(normalizado["origem_prompt"], "execucao_atual")

    def test_reuso_hipotese_recupera_prompt_da_geracao_original(self):
        registro = registro_inspecao("A2")
        chamada_original = registro["chamadas_llm"].pop()
        registro.update(hipotese_reutilizada=True, llm_calls=0)
        registro["hyde_origem"] = {"run_id": "geracao-original", "chamadas_llm": [chamada_original]}
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "curado.jsonl")[0]
        self.assertEqual(normalizado["prompt_hyde"], chamada_original["prompt"])
        self.assertEqual(normalizado["resposta_hyde"], chamada_original["resposta"])
        self.assertEqual(normalizado["origem_prompt"], "hipotese_reutilizada")
        self.assertEqual(registro["llm_calls"], 0)

    def test_retomada_recupera_chamada_historica_em_uso_origem(self):
        registro = registro_inspecao("A2")
        chamadas = registro["chamadas_llm"]
        registro.update(registro_reutilizado=True, chamadas_llm=[], llm_calls=0, retrieval_calls=0)
        registro["uso_origem"] = {"run_id": "execucao-original", "chamadas_llm": chamadas}
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "retomada.jsonl")[0]
        self.assertEqual(normalizado["prompt_hyde"], chamadas[0]["prompt"])
        self.assertEqual(normalizado["origem_prompt"], "execucao_anterior")

    def test_chamada_atual_tem_precedencia_e_orientacao_final_nao_vira_hyde(self):
        registro = registro_inspecao("A2")
        chamada = deepcopy(registro["chamadas_llm"][0])
        chamada["prompt"]["instrucoes"] = "Antiga."
        registro["hyde_origem"] = {"chamadas_llm": [chamada]}
        registro["chamadas_llm"].insert(0, {"finalidade": "orientacao", "prompt": {"instrucoes": "Final.", "entrada": "Evidências"}, "resposta": "Orientação final"})
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "a2.json")[0]
        self.assertEqual(normalizado["prompt_hyde"], registro["chamadas_llm"][1]["prompt"])
        self.assertEqual(normalizado["resposta_hyde"], registro["hipotese_hyde"])

    def test_erro_hyde_expoe_prompt_tentado_sem_inventar_texto_embeddado(self):
        registro = registro_inspecao("A2")
        registro.update(status="erro", errors=["Falha de conexão."], hipotese_hyde=None, texto_efetivo_busca=None, resultados=[], metricas=None)
        registro["chamadas_llm"][0].update(status="erro", errors=["Falha de conexão."], resposta=None)
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "erro.jsonl")[0]
        self.assertEqual(normalizado["status"], "erro")
        self.assertEqual(normalizado["errors"], registro["errors"])
        self.assertEqual(normalizado["prompt_hyde"], registro["chamadas_llm"][0]["prompt"])
        self.assertIsNone(normalizado["texto_efetivo_busca"])
        self.assertIsNone(normalizado["resposta_hyde"])
        self.assertIsNone(normalizado["metricas"])

    def test_geracao_nao_registrada_nao_e_reconstruida(self):
        registro = registro_inspecao("A2")
        registro["chamadas_llm"] = []
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "historico.jsonl")[0]
        self.assertIsNone(normalizado["prompt_hyde"])
        self.assertEqual(normalizado["origem_prompt"], "nao_registrado")
        self.assertEqual(normalizado["hipotese_hyde"], registro["hipotese_hyde"])

    def test_saida_individual_usa_arquitetura_e_identificador_compativeis(self):
        for arquitetura_antiga, arquitetura in (("A1_NAIVE", "A1"), ("A2_HYDE", "A2")):
            with self.subTest(arquitetura=arquitetura):
                registro = registro_inspecao(arquitetura)
                del registro["case_id"]
                del registro["arquitetura"]
                registro["architecture"] = arquitetura_antiga
                normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "individual.json")[0]
                self.assertEqual(normalizado["arquitetura"], arquitetura)
                self.assertEqual(normalizado["case_id"], "solicitacao_individual")

    def test_recuperacao_individual_sem_arquitetura_nao_e_declarada_a2(self):
        registro = registro_inspecao()
        del registro["arquitetura"]
        del registro["case_id"]
        normalizado = inspecionar_recuperacao.preparar_inspecao([registro], "recuperacao.json")[0]
        self.assertEqual(normalizado["arquitetura"], "RECUPERACAO")
        self.assertEqual(normalizado["case_id"], "solicitacao_individual")


class TestesArquivoInspecaoRecuperacao(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)

    def gravar(self, nome, registros, *, jsonl=True):
        caminho = self.raiz / nome
        texto = "\n".join(json.dumps(item, ensure_ascii=False) for item in registros) + "\n" if jsonl else json.dumps(registros[0], ensure_ascii=False)
        caminho.write_text(texto, encoding="utf-8")
        return caminho

    def test_html_mantem_payload_literal_seguro_e_funciona_sem_rede(self):
        malicioso = '</script><img src=x onerror="alert(1)"> & > < \u2028 \u2029'
        registro = registro_inspecao("A2")
        registro["texto_efetivo_busca"] = malicioso
        registro["resultados"][0]["conteudo"] = malicioso
        normalizados = inspecionar_recuperacao.preparar_inspecao([registro], "entrada.jsonl")
        html = inspecionar_recuperacao.gerar_html(normalizados)
        dados = extrair_dados_html(html)
        self.assertIn(json.dumps(malicioso, ensure_ascii=False), json.dumps(dados, ensure_ascii=False))
        self.assertNotIn(malicioso, html)
        self.assertNotRegex(html, r'<(?:script|link|iframe)\b[^>]*(?:src|href)=[\"\']https?://')
        self.assertNotIn(".innerHTML", html)
        self.assertNotIn("document.write(", html)

    def test_gera_arquivo_unificado_com_fontes_hashes_e_casos_sem_operacoes_externas(self):
        a1 = self.gravar("a1.jsonl", [registro_inspecao()])
        a2 = self.gravar("a2.jsonl", [registro_inspecao("A2")])
        antes = {caminho: caminho.read_bytes() for caminho in (a1, a2)}
        saida = self.raiz / "visao.html"
        with patch("socket.create_connection", side_effect=AssertionError("A inspeção não acessa serviços.")):
            resumo = inspecionar_recuperacao.gerar_inspecao([a1, a2], saida)
        self.assertEqual(Path(resumo["arquivo_saida"]), saida)
        self.assertEqual(resumo["quantidade_casos"], 1)
        self.assertEqual(resumo["quantidade_registros"], 2)
        self.assertEqual(resumo["llm_calls"], 0)
        hashes = json.dumps(resumo["fontes_sha256"])
        for caminho, dados in antes.items():
            self.assertEqual(caminho.read_bytes(), dados)
            self.assertIn(hashlib.sha256(dados).hexdigest(), hashes)
        payload = extrair_dados_html(saida.read_text(encoding="utf-8"))
        self.assertIn("caso_0001", json.dumps(payload))

    def test_aceita_json_individual_e_jsonl_no_mesmo_arquivo(self):
        individual = registro_inspecao()
        individual.pop("case_id")
        individual["architecture"] = "A1_NAIVE"
        individual.pop("arquitetura")
        a1 = self.gravar("individual.json", [individual], jsonl=False)
        a2 = self.gravar("lote.jsonl", [registro_inspecao("A2")])
        resumo = inspecionar_recuperacao.gerar_inspecao([a1, a2], self.raiz / "misto.html")
        self.assertEqual(resumo["quantidade_registros"], 2)

    def test_saida_existente_nao_e_sobrescrita(self):
        entrada = self.gravar("a1.jsonl", [registro_inspecao()])
        saida = self.raiz / "existente.html"
        saida.write_text("Conteúdo que deve ser preservado.", encoding="utf-8")
        with self.assertRaises((ValueError, FileExistsError)):
            inspecionar_recuperacao.gerar_inspecao([entrada], saida)
        self.assertEqual(saida.read_text(encoding="utf-8"), "Conteúdo que deve ser preservado.")

    def test_saida_entrada_e_extensao_inadequada_sao_rejeitadas(self):
        entrada = self.gravar("a1.jsonl", [registro_inspecao()])
        antes = entrada.read_bytes()
        with self.assertRaises(ValueError):
            inspecionar_recuperacao.gerar_inspecao([entrada], entrada)
        with self.assertRaises(ValueError):
            inspecionar_recuperacao.gerar_inspecao([entrada], self.raiz / "resultado.jsonl")
        self.assertEqual(entrada.read_bytes(), antes)

    def test_arquivo_env_nao_e_lido_como_resultado(self):
        ambiente_ficticio = self.raiz / ".env"
        ambiente_ficticio.write_text("SEGREDO_FICTICIO=nao_ler", encoding="utf-8")
        original = Path.read_bytes
        def leitura_guardada(caminho):
            if caminho == ambiente_ficticio:
                raise AssertionError("O arquivo .env não deve ser aberto nem hasheado.")
            return original(caminho)
        with patch.object(Path, "read_bytes", leitura_guardada), self.assertRaises(ValueError):
            inspecionar_recuperacao.gerar_inspecao([ambiente_ficticio], self.raiz / "nao_criar.html")
        self.assertFalse((self.raiz / "nao_criar.html").exists())

    def test_json_invalido_nao_cria_html(self):
        entrada = self.raiz / "invalido.jsonl"
        entrada.write_text('{"case_id":', encoding="utf-8")
        saida = self.raiz / "nao_criar.html"
        with self.assertRaises(ValueError):
            inspecionar_recuperacao.gerar_inspecao([entrada], saida)
        self.assertFalse(saida.exists())

    def test_cli_gera_mesmo_relatorio_offline_e_informa_arquivo(self):
        entrada = self.gravar("a1.jsonl", [registro_inspecao()])
        saida = self.raiz / "cli.html"
        console = io.StringIO()
        with patch("sys.argv", ["inspecao", "--resultados", str(entrada), "--saida", str(saida)]), redirect_stdout(console):
            inspecionar_recuperacao.principal()
        resumo = json.loads(console.getvalue())
        self.assertEqual(Path(resumo["arquivo_saida"]), saida)
        self.assertEqual(resumo["llm_calls"], 0)
        self.assertTrue(saida.is_file())


class TestesIntegracaoInspecaoRecuperacao(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)

    def test_html_existente_bloqueia_executor_antes_de_carregar_configuracao(self):
        resultado = self.raiz / "rodada.jsonl"
        inspecao = resultado.with_suffix(".inspecao.html")
        inspecao.write_text("Relatório anterior preservado.", encoding="utf-8")
        opcoes = [
            "executor", "--arquitetura", "A2", "--casos", str(self.raiz / "casos.jsonl"),
            "--referencias", str(self.raiz / "referencias.jsonl"), "--saida", str(resultado), "--inspecao",
        ]
        with patch("sys.argv", opcoes), patch.object(executar_recuperacao, "carregar_configuracao") as configuracao:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as erro:
                executar_recuperacao.principal()
        self.assertEqual(erro.exception.code, 2)
        configuracao.assert_not_called()
        self.assertFalse(resultado.exists())
        self.assertEqual(inspecao.read_text(encoding="utf-8"), "Relatório anterior preservado.")

    def test_somente_validar_com_inspecao_e_rejeitado_sem_abrir_recursos(self):
        opcoes = [
            "executor", "--arquitetura", "A2", "--casos", str(self.raiz / "casos.jsonl"),
            "--referencias", str(self.raiz / "referencias.jsonl"), "--somente-validar", "--inspecao",
        ]
        with patch("sys.argv", opcoes), patch.object(executar_recuperacao, "carregar_configuracao") as configuracao:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as erro:
                executar_recuperacao.principal()
        self.assertEqual(erro.exception.code, 2)
        configuracao.assert_not_called()

    def test_checkpoint_atualiza_html_em_vez_de_concatenar_sem_alterar_dados(self):
        registros = [registro_inspecao("A2"), registro_inspecao("A2", "caso_0002")]
        registros[0]["metricas"]["recall_5"] = 0.987  # Valor registrado deve permanecer literal.
        antes = deepcopy(registros)
        arquivo = io.StringIO()
        executar_recuperacao._atualizar_inspecao(arquivo, registros, "rodada.jsonl")
        dados_primeira = extrair_dados_html(arquivo.getvalue())
        self.assertEqual(len(dados_primeira["registros"]), 2)
        executar_recuperacao._atualizar_inspecao(arquivo, registros[:1], "rodada.jsonl")
        html = arquivo.getvalue()
        self.assertEqual(html.count("<!doctype html>"), 1)
        self.assertNotIn("caso_0002", html)
        dados = extrair_dados_html(html)
        self.assertEqual(len(dados["registros"]), 1)
        self.assertEqual(dados["registros"][0]["prompt_hyde"], registros[0]["chamadas_llm"][0]["prompt"])
        self.assertEqual(dados["registros"][0]["texto_efetivo_busca"], registros[0]["texto_efetivo_busca"])
        self.assertEqual(dados["registros"][0]["metricas"], registros[0]["metricas"])
        self.assertEqual(registros, antes)

    def test_execucao_completa_com_inspecao_usa_mesmas_operacoes_e_preserva_registros(self):
        from unittest.mock import Mock

        from iguia_ai.geracao.cliente import RespostaLlm
        from testes.test_arquiteturas_rag import ClienteLlmFalso
        from testes.test_experimento_recuperacao import TestesComandoExperimento

        for arquitetura in ("A1", "A2"):
            with self.subTest(arquitetura=arquitetura):
                base = TestesComandoExperimento("test_cli_a1_executa_busca_sem_preparar_gemini")
                self.addCleanup(base.doCleanups)
                base.setUp()
                servicos = {}
                if arquitetura == "A2":
                    cliente = ClienteLlmFalso([
                        RespostaLlm("Hipótese literal da primeira seção.", "modelo-falso"),
                        RespostaLlm("Hipótese literal da segunda seção.", "modelo-falso"),
                    ])
                    cliente.encerrar = Mock()
                    servicos["cliente"] = {"return_value": cliente}
                texto, _, _, modelo, criar_cliente, _ = base.executar(
                    arquitetura, ("--saida", str(base.saida), "--inspecao"), **servicos,
                )
                resumo = json.loads(texto[texto.index("{"):])
                caminho_html = base.saida.with_suffix(".inspecao.html")
                self.assertEqual(Path(resumo["arquivo_inspecao"]), caminho_html)
                registros = [json.loads(linha) for linha in base.saida.read_text(encoding="utf-8").splitlines()]
                payload = extrair_dados_html(caminho_html.read_text(encoding="utf-8"))
                self.assertEqual(len(payload["registros"]), 2)
                for visual, registro in zip(payload["registros"], registros, strict=True):
                    self.assertEqual(visual["texto_efetivo_busca"], registro["texto_efetivo_busca"])
                    self.assertEqual(visual["metricas"], registro["metricas"])
                    self.assertEqual(visual["resultados"], registro["resultados"])
                    if arquitetura == "A2":
                        self.assertEqual(visual["prompt_hyde"], registro["chamadas_llm"][0]["prompt"])
                        self.assertEqual(visual["resposta_hyde"], registro["chamadas_llm"][0]["resposta"])
                modelo.assert_called_once()
                self.assertEqual(base.modelo.modelo.encode.call_count, 2)
                if arquitetura == "A2":
                    criar_cliente.assert_called_once()
                    self.assertEqual(len(cliente.chamadas), 2)
                else:
                    criar_cliente.assert_not_called()


if __name__ == "__main__":
    unittest.main()
