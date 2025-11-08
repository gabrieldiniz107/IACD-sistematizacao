# IACD – Preparação do Dado

Pipeline local para preparar o dataset **Telco Customer Churn** (Hugging Face: `mnemoraorg/telco-churn-7k`) conforme os requisitos da Fase 2 – Preparação do Dado. O script `scripts/prep_data.py` trata higiene, encoding e escalonamento, gera splits reprodutíveis (70/15/15 estratificados) e exporta artefatos prontos para modelagem supervisionada.

## O que é entregue
- `data/processed/train|valid|test.parquet`: matrizes já imputadas, normalizadas (RobustScaler) e com One-Hot Encoding; a coluna `Churn` permanece como alvo binário.
- `models/preprocessor.joblib`: `ColumnTransformer` do scikit-learn contendo `Pipeline` numérico (imputação mediana + RobustScaler) e categórico (imputação moda + OneHotEncoder), garantindo replicabilidade e prevenindo vazamento.
- (Opcional) `data/processed/train_resampled.parquet`: versão balanceada com SMOTE aplicada apenas ao treino quando executado com `--smote`.
- Registro de diagnósticos no console: distribuição do alvo por split e shapes pós-transformação.

## Como executar
1. **Preparar ambiente (opcional, mas recomendado)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Rodar o pipeline**
   ```bash
   python scripts/prep_data.py \
     --seed 42 \            # random_state para splits/reprodutibilidade
     --data-dir data \      # base onde os .parquet serão escritos
     --models-dir models \  # destino do preprocessor
     --smote                # opcional: salva train_resampled.parquet
   ```
   O script baixa automaticamente o dataset do Hugging Face, limpa duplicados, converte tipos (`TotalCharges`), trata nulos (mediana/moda), reduz impacto de outliers via RobustScaler (IQR), aplica One-Hot Encoding e gera os splits 70/15/15.

> **Observação:** a entrega original solicita um notebook com o pré-processamento. Este repositório disponibiliza o pipeline como script Python; adapte-o para notebook se necessário para sua submissão final.
