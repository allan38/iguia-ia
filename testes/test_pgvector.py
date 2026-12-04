import json
import os
import re
import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.configuracao.postgres import carregar_configuracao_postgres, conectar_postgres
from iguia_ai.recuperacao.indice import calcular_hash, salvar_indice
from iguia_ai.recuperacao.pgvector import (
    buscar_por_vetor_pgvector,
    calcular_identificador_indice,
    carregar_indice_pgvector,
    importar_indice_pgvector,
    preparar_esquema,
)
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, gravar_chunks, metadados_modelo


def criar_indice_teste(raiz):
    modelo = criar_modelo_falso(limite_tokens=2048)
    chunks = (
        criar_chunk("z_primeiro"),
        criar_chunk("a_segundo"),
        replace(criar_chunk("m_terceiro"), fonte='Manual "fictício" de teste'),
    )
    caminho = raiz / "chunks.jsonl"
    gravar_chunks(caminho, chunks)
    indice = salvar_indice(
        raiz / "indice", chunks,
        np.array([[3.0, 4.0], [3.0, 4.0], [0.0, 1.0]], dtype=np.float32),
        {**metadados_modelo(modelo), "hash_corpus_sha256": calcular_hash(caminho)},
    )
    return modelo, indice, caminho


def valor_json(valor):
    valor = getattr(valor, "obj", valor)
    return json.loads(valor) if isinstance(valor, str) else valor


class CursorPostgresFalso:
    def __init__(self, conexao):
        self.conexao = conexao
        self.linhas = []

    def __enter__(self):
        return self

    def __exit__(self, tipo, erro, traceback):
        return False

    def execute(self, comando, parametros=None):
        sql = " ".join(str(comando).split()).lower()
        parametros = tuple(parametros or ())
        self.conexao.comandos.append((sql, parametros))
        self.linhas = []
        if self.conexao.erro is not None:
            raise self.conexao.erro
        if "from pg_extension" in sql:
            self.linhas = [(self.conexao.versao_extensao,)] if self.conexao.versao_extensao else []
        elif sql.startswith("insert into iguia_rag.indices"):
            registro = self.dados_insert(sql, parametros)
            identificador = parametros[0]
            self.conexao.indices[identificador] = (
                valor_json(registro["metadados"]), registro["dimensao"],
                registro["quantidade_chunks"], registro["hash_chunks_sha256"],
                registro["hash_vetores_sha256"],
            )
            self.conexao.chunks[identificador] = []
        elif sql.startswith("insert into iguia_rag.chunks"):
            registro = self.dados_insert(sql, parametros)
            identificador = parametros[0]
            if self.conexao.falha_insercao is not None and self.conexao.chunks[identificador]:
                raise self.conexao.falha_insercao
            dados = valor_json(registro["dados"])
            vetor = registro["embedding"]
            self.conexao.chunks[identificador].append((registro["posicao"], registro["id_chunk"], dados, vetor))
        elif "from iguia_rag.indices" in sql:
            registro = self.conexao.indices.get(parametros[0])
            self.linhas = [deepcopy(registro)] if registro else []
        elif "from iguia_rag.chunks" in sql and "<=>" in sql:
            identificador = next(valor for valor in parametros if isinstance(valor, str) and valor in self.conexao.indices)
            limite = next(valor for valor in reversed(parametros) if isinstance(valor, int))
            # Retorno controlado: a correção matemática é verificada no teste real opcional.
            linhas = sorted(self.conexao.chunks[identificador], key=lambda item: item[0])[:limite]
            self.linhas = [
                (posicao, identificador_chunk, deepcopy(dados), 1.0 if posicao < 2 else 0.8)
                for posicao, identificador_chunk, dados, _ in linhas
            ]
        elif "from iguia_rag.chunks" in sql:
            linhas = sorted(self.conexao.chunks.get(parametros[0], []), key=lambda item: item[0])
            self.linhas = [(len(linhas),)] if "count(*)" in sql else deepcopy(linhas)
        return self

    def dados_insert(self, sql, parametros):
        colunas = re.search(r"insert into [\w.]+\s*\(([^)]+)\)", sql).group(1)
        nomes = [coluna.strip() for coluna in colunas.split(",")]
        return dict(zip(nomes, parametros, strict=True))

    def executemany(self, comando, sequencias):
        for parametros in sequencias:
            self.execute(comando, parametros)

    def fetchone(self):
        return self.linhas[0] if self.linhas else None

    def fetchall(self):
        return self.linhas


class ConexaoPostgresFalsa:
    def __init__(self):
        self.indices = {}
        self.chunks = {}
        self.comandos = []
        self.versao_extensao = "0.8.2"
        self.erro = None
        self.falha_insercao = None
        self.fechada = False

    def __enter__(self):
        return self

    def __exit__(self, tipo, erro, traceback):
        self.close()
        return False

    @contextmanager
    def transaction(self, **opcoes):
        indices, chunks = deepcopy(self.indices), deepcopy(self.chunks)
        try:
            yield
        except Exception:
            self.indices, self.chunks = indices, chunks
            raise
        finally:
            if opcoes.get("force_rollback"):
                self.indices, self.chunks = indices, chunks

    def cursor(self):
        return CursorPostgresFalso(self)

    def close(self):
        self.fechada = True


class TestesConfiguracaoPostgres(unittest.TestCase):
    def setUp(self):
        carregar = patch("iguia_ai.configuracao.postgres.carregar_ambiente", return_value=False)
        carregar.start()
        self.addCleanup(carregar.stop)

    def test_configuracao_por_ambiente_nao_expoe_senha_na_representacao(self):
        with patch.dict(os.environ, {"PGPASSWORD": "senha-ficticia-de-teste"}, clear=True):
            configuracao = carregar_configuracao_postgres()
        self.assertEqual(configuracao.host, "localhost")
        self.assertEqual(configuracao.porta, 5432)
        self.assertEqual(configuracao.banco, "iguia_rag")
        self.assertEqual(configuracao.usuario, "postgres")
        self.assertNotIn("senha-ficticia-de-teste", repr(configuracao))

    def test_driver_recebe_campos_separados_e_timeout_configurado(self):
        ambiente = {
            "PGHOST": "servidor-de-teste", "PGPORT": "6543", "PGDATABASE": "banco-de-teste",
            "PGUSER": "usuario-de-teste", "PGPASSWORD": "senha-ficticia", "PGCONNECT_TIMEOUT": "9",
        }
        with patch.dict(os.environ, ambiente, clear=True):
            configuracao = carregar_configuracao_postgres()
        conexao = Mock()
        driver = SimpleNamespace(connect=Mock(return_value=conexao), Error=OSError)
        with patch.dict("sys.modules", {"psycopg": driver}):
            self.assertIs(conectar_postgres(configuracao), conexao)
        driver.connect.assert_called_once_with(
            host="servidor-de-teste", port=6543, dbname="banco-de-teste",
            user="usuario-de-teste", password="senha-ficticia", connect_timeout=9,
        )

    def test_erro_do_driver_nao_revela_senha_ou_dsn(self):
        with patch.dict(os.environ, {"PGPASSWORD": "senha-ficticia-confidencial"}, clear=True):
            configuracao = carregar_configuracao_postgres()
        driver = SimpleNamespace(
            connect=Mock(side_effect=OSError("postgresql://usuario:senha-ficticia-confidencial@host/banco")),
            Error=OSError,
        )
        with patch.dict("sys.modules", {"psycopg": driver}), self.assertRaises(OSError) as falha:
            conectar_postgres(configuracao)
        self.assertNotIn("senha-ficticia-confidencial", str(falha.exception))
        self.assertNotIn("postgresql://", str(falha.exception))

    def test_senha_ausente_e_rejeitada_antes_de_conectar(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            carregar_configuracao_postgres()

    def test_porta_e_timeout_invalidos_nao_passam_para_driver(self):
        for campo, valores in (
            ("PGPORT", ("0", "65536", "texto")),
            ("PGCONNECT_TIMEOUT", ("0", "-1", "texto")),
        ):
            for valor in valores:
                with (
                    self.subTest(campo=campo, valor=valor),
                    patch.dict(os.environ, {"PGPASSWORD": "senha-ficticia", campo: valor}, clear=True),
                    self.assertRaises(ValueError),
                ):
                    carregar_configuracao_postgres()


class TestesPersistenciaPgvector(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.modelo, self.indice, self.caminho = criar_indice_teste(self.raiz)
        self.conexao = ConexaoPostgresFalsa()

    def importar(self):
        return importar_indice_pgvector(self.conexao, self.indice)

    def test_identificador_depende_do_indice_e_e_estavel_na_ordem_das_chaves(self):
        metadados = self.indice.metadados
        primeiro = calcular_identificador_indice(metadados)
        invertidos = dict(reversed(list(metadados.items())))
        self.assertEqual(primeiro, calcular_identificador_indice(invertidos))
        self.assertRegex(primeiro, r"^[0-9a-f]{64}$")
        for campo, valor in (
            ("hash_corpus_sha256", "f" * 64),
            ("hash_matriz_sha256", "e" * 64),
            ("revisao_modelo", "d" * 40),
            ("dimensao", 3),
        ):
            with self.subTest(campo=campo):
                self.assertNotEqual(primeiro, calcular_identificador_indice({**metadados, campo: valor}))

    def test_importar_e_carregar_preservam_metadados_fragmentos_e_ordem(self):
        corpus_original = self.caminho.read_bytes()
        importado = self.importar()
        carregado = carregar_indice_pgvector(self.conexao, importado.identificador)
        self.assertEqual(carregado.metadados, self.indice.metadados)
        self.assertEqual(carregado.chunks, self.indice.chunks)
        self.assertEqual([chunk.id_chunk for chunk in carregado.chunks], ["z_primeiro", "a_segundo", "m_terceiro"])
        for atual, original in zip(carregado.chunks, self.indice.chunks, strict=True):
            self.assertEqual(asdict(atual), asdict(original))
            self.assertIsInstance(atual.fragmentos, tuple)
            self.assertIsInstance(atual.fragmentos_contexto, tuple)
        self.assertEqual(self.caminho.read_bytes(), corpus_original)
        self.modelo.modelo.encode.assert_not_called()

    def test_reimportar_o_mesmo_indice_reusa_sem_novas_escritas_ou_embeddings(self):
        primeiro = self.importar()
        self.conexao.comandos.clear()
        segundo = self.importar()
        self.assertEqual(primeiro.identificador, segundo.identificador)
        self.assertEqual(segundo.chunks, self.indice.chunks)
        self.assertFalse(any(sql.startswith("insert ") for sql, _ in self.conexao.comandos))
        self.assertEqual(len(self.conexao.indices), 1)
        self.assertEqual(len(self.conexao.chunks[primeiro.identificador]), 3)
        self.modelo.modelo.encode.assert_not_called()

    def test_payload_adulterado_e_detectado_na_carga_e_no_reuso(self):
        indice = self.importar()
        linha = self.conexao.chunks[indice.identificador][0]
        dados = {**linha[2], "texto_recuperacao": "Texto adulterado no banco."}
        self.conexao.chunks[indice.identificador][0] = (*linha[:2], dados, linha[3])
        for operacao in (
            lambda: carregar_indice_pgvector(self.conexao, indice.identificador),
            self.importar,
        ):
            with self.subTest(operacao=operacao), self.assertRaises((ValueError, RuntimeError)):
                operacao()

    def test_vetor_adulterado_e_detectado_na_carga(self):
        indice = self.importar()
        linha = self.conexao.chunks[indice.identificador][0]
        self.conexao.chunks[indice.identificador][0] = (*linha[:3], "[1,0]")
        with self.assertRaises((ValueError, RuntimeError)):
            carregar_indice_pgvector(self.conexao, indice.identificador)

    def test_extensao_ausente_e_rejeitada_sem_instalacao_automatica(self):
        self.conexao.versao_extensao = None
        with self.assertRaises(ValueError):
            preparar_esquema(self.conexao)
        self.assertFalse(any("create extension" in sql for sql, _ in self.conexao.comandos))

    def test_indice_inexistente_nao_fabrica_chunks(self):
        with self.assertRaises((ValueError, RuntimeError)):
            carregar_indice_pgvector(self.conexao, "a" * 64)

    def test_indice_local_inconsistente_e_rejeitado_antes_de_sql(self):
        invalidos = (
            replace(self.indice, metadados={**self.indice.metadados, "dimensao": 3}),
            replace(self.indice, metadados={**self.indice.metadados, "ids_chunks": list(reversed(self.indice.metadados["ids_chunks"]))}),
            replace(self.indice, metadados={**self.indice.metadados, "hash_corpus_sha256": "invalido"}),
            replace(self.indice, matriz=self.indice.matriz.astype(np.float64)),
            replace(self.indice, matriz=np.zeros_like(self.indice.matriz)),
        )
        for indice in invalidos:
            with self.subTest(indice=indice.metadados), self.assertRaises(ValueError):
                importar_indice_pgvector(self.conexao, indice)
        self.assertFalse(self.conexao.comandos)

    def test_importacao_falha_reverte_indice_e_chunks_parciais_sem_revelar_dsn(self):
        erro_driver = type("ErroDriverFalso", (Exception,), {"__module__": "psycopg.errors"})
        self.conexao.falha_insercao = erro_driver("postgresql://usuario:senha-ficticia@host/banco")
        with self.assertRaises(OSError) as falha:
            self.importar()
        self.assertEqual(self.conexao.indices, {})
        self.assertEqual(self.conexao.chunks, {})
        self.assertNotIn("senha-ficticia", str(falha.exception))
        self.assertNotIn("postgresql://", str(falha.exception))

    def test_ids_de_linha_adulterados_sao_rejeitados_sem_reinterpretar_payload(self):
        indice = self.importar()
        linha = self.conexao.chunks[indice.identificador][0]
        self.conexao.chunks[indice.identificador][0] = (linha[0], "id_adulterado", *linha[2:])
        with self.assertRaises(ValueError):
            carregar_indice_pgvector(self.conexao, indice.identificador)

    def test_busca_usa_cosseno_parametrizado_e_desempate_por_posicao(self):
        indice = self.importar()
        self.conexao.comandos.clear()
        resultados = buscar_por_vetor_pgvector(indice, np.array([6.0, 8.0]), top_k=2)
        self.assertEqual([resultado.chunk.id_chunk for resultado in resultados], ["z_primeiro", "a_segundo"])
        self.assertEqual([resultado.similaridade for resultado in resultados], [1.0, 1.0])
        busca = [(sql, parametros) for sql, parametros in self.conexao.comandos if "<=>" in sql]
        self.assertEqual(len(busca), 1)
        sql, parametros = busca[0]
        self.assertIn("order by", sql)
        self.assertRegex(sql, r"order by[^;]*posicao")
        self.assertIn("limit %s", sql)
        self.assertNotIn(indice.identificador, sql)
        self.assertIn(indice.identificador, parametros)
        self.assertIn(2, parametros)
        self.assertNotIn("hnsw", sql)
        self.assertNotIn("ivfflat", sql)

    def test_consultas_invalidas_nao_sao_enviadas_ao_banco(self):
        indice = self.importar()
        self.conexao.comandos.clear()
        for vetor in (
            np.array([0.0, 0.0]), np.array([np.nan, 1.0]), np.array([np.inf, 1.0]),
            np.array([1.0, 2.0, 3.0]), np.array([[1.0, 0.0]]),
        ):
            with self.subTest(vetor=vetor), self.assertRaises(ValueError):
                buscar_por_vetor_pgvector(indice, vetor)
        for top_k in (0, -1, True, 1.5):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                buscar_por_vetor_pgvector(indice, np.array([1.0, 0.0]), top_k)
        self.assertFalse(self.conexao.comandos)


if __name__ == "__main__":
    unittest.main()
