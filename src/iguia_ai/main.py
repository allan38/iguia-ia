import argparse
import json
from dataclasses import asdict
from pathlib import Path

from iguia_ai.chunking.avaliacao_tamanhos import inventariar_unidades, resumir_tamanhos
from iguia_ai.processamento_corpus import carregar_corpus, gerar_chunks_corpus


def principal():
    argumentos = argparse.ArgumentParser(description="Ingestão e chunking do corpus completo.")
    argumentos.add_argument("--max-palavras", type=int, default=350)
    argumentos.add_argument("--saida", type=Path, default=None)
    opcoes = argumentos.parse_args()
    if opcoes.max_palavras < 1:
        argumentos.error("--max-palavras deve ser positivo.")
    raiz = Path(__file__).resolve().parents[2]
    manual, portaria, cobertura = carregar_corpus(raiz)
    comparacoes = []
    chunks_escolhidos = []
    for limite in sorted({250, 350, 500, opcoes.max_palavras}):
        chunks = gerar_chunks_corpus(manual, portaria, limite)
        resumo = resumir_tamanhos(chunks, limite)
        resumo["por_fonte"] = {
            fonte: resumir_tamanhos([c for c in chunks if c.fonte == fonte], limite)
            for fonte in sorted({c.fonte for c in chunks})
        }
        comparacoes.append(resumo)
        if limite == opcoes.max_palavras:
            chunks_escolhidos = chunks
        print(
            f"Limite {limite}: {len(chunks)} chunks; "
            f"mediana {resumo['conteudo']['mediana_palavras']} palavras; "
            f"p95 {resumo['conteudo']['p95_palavras']}; "
            f"{len(resumo['pendencias'])} pendências de tamanho."
        )
    inventario = inventariar_unidades(manual + portaria, chunks_escolhidos, opcoes.max_palavras)
    if any(unidade["situacao"] == "SEM_CHUNK" for unidade in inventario):
        raise ValueError("Há unidades sem chunks; consulte o inventário.")
    relatorio = {
        **cobertura,
        "max_palavras_selecionado": opcoes.max_palavras,
        "secoes_numeradas_manual": sum(s.id_secao != "introducao" for s in manual),
        "unidades_manual": len(manual), "inclui_introducao_manual": True,
        "artigos_portaria": sum(s.id_secao != "preambulo" for s in portaria),
        "inclui_preambulo_portaria": True,
        "sobreposicao": 0,
        "observacoes": [
            "Cobertura das unidades reconhecidas não comprova qualidade de recuperação ou completude do parsing.",
            "Itens e sentenças grandes são preservados e sinalizados, sem truncamento.",
            "Seções contendo apenas títulos permanecem como chunks neste incremento.",
            "Fragmentos do conteúdo e do contexto legal são preservados separadamente.",
            "As razões 3, 4 e 5 caracteres/token são cenários aritméticos; não são contagens reais ou intervalos garantidos.",
            "O custo de embeddings depende dos tokens indexados e da frequência de reindexação.",
            "O custo da LLM depende do contexto recuperado, pergunta, instruções, histórico e resposta.",
            "Menos chunks não garante menor custo: chunks maiores podem aumentar o contexto por consulta.",
            "Sem modelo, tokenizer e preços definidos, não há estimativa monetária confiável.",
            "O limite incide sobre o conteúdo; texto_recuperacao inclui contexto adicional e é medido separadamente.",
        ],
        "inventario": inventario,
        "comparacoes": comparacoes,
    }
    destino = opcoes.saida or raiz / "dados/processados"
    destino.mkdir(parents=True, exist_ok=True)
    caminho_chunks = destino / "chunks.jsonl"
    with caminho_chunks.open("w", encoding="utf-8") as arquivo:
        for chunk in chunks_escolhidos:
            arquivo.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    caminho_relatorio = destino / "relatorio_corpus.json"
    caminho_relatorio.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manual: {len(manual) - 1} seções e introdução. Portaria: {len(portaria) - 1} artigos e preâmbulo.")
    print(f"Chunks: {caminho_chunks}")
    print(f"Relatório: {caminho_relatorio}")
    print("Tokens apresentados no relatório são cenários; nenhuma chamada paga foi realizada.")


if __name__ == "__main__":
    principal()
