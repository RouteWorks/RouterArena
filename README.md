<div align="center">
  <img src="images/routerarena_logo_v2.png" alt="RouterArena logo" height="96" />

  <br>
  <p>
    <a href="https://huggingface.co/blog/JerryPotter/who-routes-the-routers"><img alt="Blog" src="https://img.shields.io/badge/Blog-Read-FF5722?logo=rss&logoColor=white&labelColor=555555"></a>
    <a href="https://arxiv.org/abs/2510.00202"><img alt="arXiv: RouterArena" src="https://img.shields.io/badge/arXiv-RouterArena-b31b1b?logo=arxiv&logoColor=white&labelColor=555555"></a>
    <a href="https://huggingface.co/datasets/RouteWorks/RouterArena"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/%20Hugging%20Face-Dataset-yellow?logo=huggingface&logoColor=white&labelColor=555555"></a>
    <br>
  </p>

</div>

<h1 align="center"> Make Router Evaluation Open and Standardized </h1>

<p align="center">
  <img src="images/routerarena-diagram.png" alt="RouterArena Diagram" width="700" />
</p>

**RouterArena** is an open evaluation platform and leaderboard for **LLM routers**—systems that automatically select the best model for a given query. As the LLM ecosystem diversifies with models varying in size, capability, and cost, **routing** has become critical for balancing performance and cost. Yet, LLM routers currently lack a standardized evaluation framework to assess how effectively they trade off accuracy, cost, and other related metrics.

RouterArena bridges this gap by providing an open evaluation platform and benchmarking framework for both open-source and commercial routers. It has the following key features:

- 🌍 **Diverse Data Coverage**: A principly-constructed, diverse evaluation dataset spanning 9 domains and 44 categories with easy, medium, and hard difficulty levels.
- 📊 **Comprehensive Metrics**: Five router-critical metrics measuring accuracy, cost, optimality, robustness, and latency.
- ⚙️ **Automated Evaluation**: An automated evaluation framework to simplify the evaluation process for open-source and commercial routers.
- 🏆 **Live Leaderboard**: A live leaderboard to track the performance of routers across multiple dimensions.

*We aim for RouterArena to serve as a foundation for the community to evaluate, understand, and advance LLM routing systems.*

> [!IMPORTANT]
> **RouterArena is an evaluation-only dataset.** Submissions that train, fit, or tune any router component on RouterArena data (including the label files) will be rejected, and any accepted submission found in violation will be withdrawn. This includes:
> - **Routing by dataset or template.** Routing must depend on the query's own content, not on which RouterArena dataset it comes from: for example, not by matching the instruction text the evaluation harness adds to each dataset, and not by reading `config/eval_config/`.
> - **Building router data from RouterArena's templates or configs.** Calibration or training prompts must not be rendered with RouterArena's prompt templates or config files.
> - **Reusing other submissions' answers.** Every row must come from the router's own model calls, or unchanged from RouterArena's official cached answers in `cached_results/`. Answers copied from other submissions' prediction files are not accepted. A router that uses the official cache must still choose the model for each query from that query alone; the cached answers and their scores must not inform the choice.

# Current Leaderboard

For more details, please see our [website](https://routeworks.github.io/leaderboard) and [blog](https://huggingface.co/blog/JerryPotter/who-routes-the-routers).

| Rank | Router | Affiliation | Acc-Cost Arena | Accuracy | Cost/1K Queries | Optimal Selection | Optimal Cost | Optimal Accuracy | Latency | Robustness |
|------|--------------------|-----------------------------|--------|----------|---------|-----------------|--------------|----------------|---------|------------|
| 🥇 | [DT-Router](https://antdigital.com/products)&nbsp;[[Code]](https://github.com/antgroup/DTRouter) | 💼&nbsp;Ant Digital Technologies | 78.59 | 82.54 | $0.67 | — | — | — | — | 75.00 |
| 🥈 | [Liner Router v2](https://platform.liner.com) | 💼&nbsp;Liner | 78.24 | 81.49 | $0.50 | — | — | — | — | 93.57 |
| 🥉 | [Prakani Router 1.1](https://github.com/Prakani/prakani-router) | 🎓&nbsp;Prakani Harness | 78.11 | 81.90 | $0.65 | 29.34 | 23.48 | 94.74 | — | 81.19 |
| 4 | [OpenGateway og/auto](https://opengateway.ai) | 💼&nbsp;Sionic AI | 77.95 | 82.26 | $0.83 | — | — | — | — | 77.14 |
| 5 | [AutoModelRouter]() | 💼&nbsp;KT | 77.83 | 81.95 | $0.77 | 23.80 | 45.06 | 94.89 | — | 88.33 |
| 6 | [Divyam](https://divyam.ai) | 👤&nbsp;[@samikd](https://github.com/samikd) | 77.60 | 81.24 | $0.64 | 16.72 | 23.22 | 93.31 | — | 75.71 |
| 7 | [AlpRouter](https://alprouter.com) | 👤&nbsp;[@leopard627](https://github.com/leopard627) | 77.56 | 82.01 | $0.91 | — | — | — | — | 96.67 |
| 8 | [BizRouter](https://bizrouter.ai)&nbsp;★ | 💼&nbsp;BizRouter | 77.40 | 82.06 | $1.00 | — | — | — | — | 97.38 |
| 9 | [subin0-router]() | 👤&nbsp;[@subin0-kim](https://github.com/subin0-kim) | 77.13 | 81.11 | $0.78 | — | — | — | — | 78.33 |
| 10 | [f-router-v2]() | 👤&nbsp;[@ehanmire](https://github.com/ehanmire) | 76.99 | 81.66 | $1.05 | — | — | — | — | 98.33 |
| 11 | [ATRouter]() | 👤&nbsp;[@Hyeon-kki](https://github.com/Hyeon-kki) | 76.83 | 80.13 | $0.58 | — | — | — | — | 85.48 |
| 12 | [SapientAI Auto Router v2]() | 💼&nbsp;Publicis Sapient | 76.76 | 79.71 | $0.49 | — | — | — | — | 81.43 |
| 13 | [Taek-Router]() | 👤&nbsp;[@Develeste](https://github.com/Develeste) | 76.66 | 79.66 | $0.51 | — | — | — | — | 79.76 |
| 14 | [Liner Router](https://platform.liner.com) | 💼&nbsp;Liner | 76.61 | 78.90 | $0.34 | — | — | — | — | 89.76 |
| 15 | [Sqwish Router](https://www.sqwish.ai/) | 👤&nbsp;[@namitha-sqwish](https://github.com/namitha-sqwish) | 76.48 | 80.20 | $0.74 | 12.86 | 29.20 | 94.10 | — | 51.67 |
| 16 | [R\*\*2: Reasonometry Router]() | 👤&nbsp;[@sashakolpakov](https://github.com/sashakolpakov) | 76.48 | 79.35 | $0.48 | — | — | — | — | 99.76 |
| 17 | [KT-ModelRouter](https://github.com/KT-A-Autonomous-Tech-Team/ModelRouter) | 👤&nbsp;[@DusanBaek](https://github.com/DusanBaek) | 76.43 | 78.57 | $0.32 | — | — | — | — | 80.48 |
| 18 | [LLM Router](https://github.com/ypollak2/llm-router)&nbsp;[[PyPI]](https://pypi.org/project/llm-routing/) | 👤&nbsp;[@ypollak2](https://github.com/ypollak2) | 76.07 | 78.89 | $0.49 | — | — | — | — | 100.00 |
| 19 | [argrouter](https://github.com/Harunercul/argrouter) | 👤&nbsp;[@Harunercul](https://github.com/Harunercul) | 76.07 | 79.12 | $0.55 | 23.97 | 60.94 | 92.01 | — | 93.10 |
| 20 | [IQ Routing](https://iq-routing.com) | 👤&nbsp;[@George-Avila](https://github.com/George-Avila) | 76.01 | 80.32 | $0.99 | — | — | — | — | 96.19 |
| 21 | [SapientAI Auto Router]() | 💼&nbsp;Publicis Sapient | 75.89 | 78.61 | $0.47 | 5.77 | 20.16 | 92.31 | — | 73.33 |
| 22 | [Cross-Router]() | 👤&nbsp;[@JiaHg](https://github.com/JiaHg) | 75.15 | 78.02 | $0.55 | 44.67 | 38.74 | 90.90 | — | 67.14 |
| 23 | [nadir-caliper]()&nbsp;★ | 👤&nbsp;[@doramirdor](https://github.com/doramirdor) | 74.97 | 76.60 | $0.26 | — | — | — | — | 79.76 |
| 24 | [BARouter]() | 👤&nbsp;[@zulk2002](https://github.com/zulk2002) | 74.13 | 76.68 | $0.51 | 65.50 | 53.28 | 93.89 | — | 68.81 |
| 25 | [vLLM‑SR](https://vllm-semantic-router.com/)&nbsp;[[Code]](https://github.com/vllm-project/semantic-router)&nbsp;[[HF]](https://huggingface.co/llm-semantic-router) | 🎓&nbsp;vLLM SR Team | 74.04 | 76.91 | $0.62 | 23.56 | 30.75 | 89.08 | — | 67.62 |
| 26 | [NuRoute Artemis](https://nuroute.ai) | 💼&nbsp;NuRoute | 73.78 | 76.52 | $0.59 | — | — | — | — | 80.00 |
| 27 | [R2-Router](https://arxiv.org/abs/2602.02823/) | 🎓&nbsp;UCF | 73.71 | 73.95 | $0.10 | — | — | — | — | 92.86 |
| 28 | [OrcaRouter‑Adaptive](https://www.orcarouter.ai/)&nbsp;[[Code]](https://github.com/Continuum-AI-Corp/OrcaRouter-Lite)&nbsp;[[Paper]](https://arxiv.org/abs/2605.30736)&nbsp;[[X]](https://x.com/orcarouter) | 🎓&nbsp;[Continuum&nbsp;AI](https://www.continuum01.ai/) | 72.86 | 76.09 | $0.83 | — | — | — | — | 22.62 |
| 29 | [Krusch Cascade Router](https://github.com/kruschdev/krusch-cascade-router) | 👤&nbsp;[@kruschdev](https://github.com/kruschdev) | 72.81 | 74.83 | $0.43 | — | — | — | — | 91.43 |
| 30 | [Nadir Router](https://github.com/NadirRouter/NadirClaw)&nbsp;★ | 🎓&nbsp;NadirRouter | 71.93 | 74.60 | $0.68 | — | — | — | — | 25.48 |
| 31 | [Hybrid Router]() | 👤&nbsp;[@mikemao27](https://github.com/mikemao27) | 71.30 | 71.79 | $0.16 | 14.66 | 54.93 | 92.83 | — | 96.67 |
| 32 | [f-router]() | 👤&nbsp;[@ehanmire](https://github.com/ehanmire) | 71.29 | 72.00 | $0.19 | — | — | — | — | 87.14 |
| 33 | [Weave Router](https://workweave.ai) | 🎓&nbsp;Weave | 70.85 | 76.60 | $2.61 | — | — | — | — | 100.00 |
| 34 | [chuzom-solo-v32]() | 👤&nbsp;[@ypollak2](https://github.com/ypollak2) | 70.73 | 71.07 | $0.14 | — | — | — | — | 100.00 |
| 35 | [Azure-Model-Router](https://ai.azure.com/catalog/models/model-router)&nbsp;[[Web]](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/model-router) | 💼&nbsp;Microsoft | 70.67 | 73.29 | $0.75 | — | — | — | — | 71.43 |
| 36 | [AsiaInfo-Router]() | 👤&nbsp;[@Uncle-LL](https://github.com/Uncle-LL) | 70.28 | 76.20 | $2.87 | — | — | — | — | 69.52 |
| 37 | [Auto Router]() | 👤&nbsp;[@cxf2015](https://github.com/cxf2015) | 70.22 | 70.86 | $0.20 | 41.16 | 70.67 | 86.13 | — | 49.52 |
| 38 | [Corealis Router](https://corealis.ch) | 💼&nbsp;Corealis | 70.20 | 76.29 | $3.04 | — | — | — | — | 95.00 |
| 39 | [cruq-router]() | 👤&nbsp;[@nabaruns](https://github.com/nabaruns) | 70.07 | 71.93 | $0.51 | — | — | — | — | 81.67 |
| 40 | [Lynkr]() | 👤&nbsp;[@vishalveerareddy123](https://github.com/vishalveerareddy123) | 68.29 | 69.20 | $0.31 | 17.13 | 21.89 | 85.05 | — | 92.38 |
| 41 | [MIRT‑BERT](https://arxiv.org/pdf/2506.01048)&nbsp;[[Code]](https://github.com/Mercidaiha/IRT-Router) | 🎓&nbsp;USTC | 66.89 | 66.88 | $0.15 | 3.44 | 19.62 | 78.18 | 27.03 | 61.19 |
| 42 | [NIRT‑BERT](https://arxiv.org/pdf/2506.01048)&nbsp;[[Code]](https://github.com/Mercidaiha/IRT-Router) | 🎓&nbsp;USTC | 66.12 | 66.34 | $0.21 | 3.83 | 14.04 | 77.88 | 10.42 | 49.29 |
| 43 | [GPT‑5](https://openai.com/index/introducing-gpt-5/) | 💼&nbsp;OpenAI | 64.32 | 73.96 | $10.02 | — | — | — | — | — |
| 44 | [Chayan](https://huggingface.co/adaptive-classifier/chayan)&nbsp;[[HF]](https://huggingface.co/adaptive-classifier/chayan) | 🎓&nbsp;Adaptive&nbsp;Classifier | 64.11 | 65.34 | $0.61 | 43.03 | 43.75 | 88.74 | — | — |
| 45 | [CARROT](https://arxiv.org/abs/2502.03261)&nbsp;[[Code]](https://github.com/somerstep/CARROT)&nbsp;[[HF]](https://huggingface.co/CARROT-LLM-Routing) | 🎓&nbsp;UMich | 63.87 | 67.21 | $2.06 | 2.68 | 6.77 | 78.63 | 1.50 | 89.05 |
| 46 | [RouterBench‑MLP](https://arxiv.org/pdf/2403.12031)&nbsp;[[Code]](https://github.com/withmartian/routerbench)&nbsp;[[HF]](https://huggingface.co/datasets/withmartian/routerbench) | 🎓&nbsp;Martian | 57.56 | 61.62 | $4.83 | 13.39 | 24.45 | 83.32 | 90.91 | 80.00 |
| 47 | [NotDiamond](https://www.notdiamond.ai/) | 💼&nbsp;NotDiamond | 57.29 | 60.83 | $4.10 | 1.55 | 2.14 | 76.81 | — | 55.91 |
| 48 | [GraphRouter](https://arxiv.org/abs/2410.03834)&nbsp;[[Code]](https://github.com/ulab-uiuc/GraphRouter) | 🎓&nbsp;UIUC | 57.22 | 57.00 | $0.34 | 4.73 | 38.33 | 74.25 | 2.70 | 94.29 |
| 49 | [RouterBench‑KNN](https://arxiv.org/pdf/2403.12031)&nbsp;[[Code]](https://github.com/withmartian/routerbench)&nbsp;[[HF]](https://huggingface.co/datasets/withmartian/routerbench) | 🎓&nbsp;Martian | 55.48 | 58.69 | $4.27 | 13.09 | 25.49 | 78.77 | 1.33 | 83.33 |
| 50 | [RouteLLM](https://arxiv.org/abs/2406.18665)&nbsp;[[Code]](https://github.com/lm-sys/RouteLLM)&nbsp;[[HF]](https://huggingface.co/routellm) | 🎓&nbsp;Berkeley | 48.07 | 47.04 | $0.27 | 99.72 | 99.63 | 68.76 | 0.40 | 100.00 |
| 51 | [RouterDC](https://arxiv.org/abs/2409.19886)&nbsp;[[Code]](https://github.com/shuhao02/RouterDC) | 🎓&nbsp;SUSTech | 33.75 | 32.01 | $0.07 | 39.84 | 73.00 | 49.05 | 10.75 | 85.24 |

> **Under review:** Paix2 ([#164](https://github.com/RouteWorks/RouterArena/pull/164)) and AgentForge Router ([#111](https://github.com/RouteWorks/RouterArena/pull/111)) are temporarily removed from the ranking pending an integrity review. See [#211](https://github.com/RouteWorks/RouterArena/issues/211) and [#259](https://github.com/RouteWorks/RouterArena/issues/259). R2-Router's earlier entry ([#68](https://github.com/RouteWorks/RouterArena/pull/68), see [#258](https://github.com/RouteWorks/RouterArena/issues/258)) was replaced by its resubmission ([#284](https://github.com/RouteWorks/RouterArena/pull/284)), which is ranked above.

🎓 Open-source  💼 Closed-source 

★ Cost does not yet include the LLM calls the router makes to choose a model. We have asked the authors to add them (see "Routers that call LLMs themselves" under [Submitting to the leaderboard](#submitting-to-the-leaderboard)), and the mark goes once they do.

<!-- <p align="center">
  <img src="images/leaderboard.png" alt="Make GPU Sharing Flexible and Easy" width="500" />
</p> -->

<!-- # Have your router on the leaderboard! -->

# Evaluating Your Router

## 1. Setup

### Step 1.1: Install uv and RouterArena

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd RouterArena
uv sync
```

### Step 1.2: Download Dataset
Download the dataset from [HF dataset](https://huggingface.co/datasets/RouteWorks/RouterArena).

```bash
uv run python ./scripts/process_datasets/prep_datasets.py
```

### Step 1.3: Set Up API Keys (Optional)

In the project root, copy `.env.example` as `.env` and update the API keys in `.env`. This step is **required only if you use our pipeline for LLM inferences**.

```bash
# Example .env file
OPENAI_API_KEY=<Your-Key>
ANTHROPIC_API_KEY=<Your-Key>
# ...
```

See the [`ModelInference`](./llm_inference/model_inference.py) class for the complete list of supported providers and required environment variables. You can extend that class to support more models, or submit a GitHub issue to request support for new providers.

[Atlas Cloud](https://www.atlascloud.ai/docs?utm_source=github&utm_medium=link&utm_campaign=RouterArena) (an OpenAI-compatible gateway) is available for any of its models: set `ATLASCLOUD_API_KEY` and name the model `atlascloud/<vendor>/<model>`, e.g. `atlascloud/deepseek-ai/deepseek-v4.1-flash`. Get a key from the [Atlas Cloud console](https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=RouterArena).

## 2. Get Routing Decisions

Follow the steps below to obtain your router's model choices for each query. Start with the `sub_10` split (a 10% subset) for local testing. Once your setup works, you can evaluate:
- on the `full` dataset for full local evaluation and official leaderboard submission.
- on the `robustness` dataset for robustness evaluation.

### Step 2.1: Prepare Config File

Create a config file in `./router_inference/config/<router_name>.json`. An example config file is included [here](./router_inference/config/your-router.json).

```json
{
  "pipeline_params": {
      "router_name": "your-router",
      "router_cls_name": "your_router_class_name",
      "models": [
          "gpt-4o-mini",
          "claude-3-haiku-20240307",
          "gemini-2.0-flash-001"
      ]
  }
}
```

Every model in your config needs a price. Prices live in [`model_cost/model_profiles.yaml`](./model_cost/model_profiles.yaml): one entry per model, keyed by its OpenRouter id, with the other spellings of the same model as aliases. If your model is listed under another spelling, add yours to its `aliases`. For a new model, add an entry with its price per million tokens and a link to the published price:

```yaml
  "openai/gpt-4o-mini":
    price: {input: 0.15, output: 0.6}
    aliases: ["gpt-4o-mini"]
    as_of: "2026-10-31"
    source: "https://openrouter.ai/openai/gpt-4o-mini"
```

Then regenerate [`model_cost/model_cost.json`](./model_cost/model_cost.json), which the evaluator reads, with `python scripts/pricing/build_model_cost.py`. A model name with no entry is charged the highest price in the table.

For a model your router runs itself (on-device or self-hosted), don't enter your own cost. Add `local: {base: <id of the listed model whose weights you serve>, bits: <weight precision>}`, or `local: {active_params_b: <active parameters in billions>, bits: <...>}` if no listed model has these weights, plus `sync: false`. Then run `python scripts/pricing/local_price.py --write`, which prices it by [`model_cost/local_pricing.yaml`](./model_cost/local_pricing.yaml): the listed model's price, or the market price of an open-weight model of that size, times a quantization factor.

> [!NOTE]
> Ensure all models in your above config files are listed in [`./universal_model_names.py`](./universal_model_names.py). If you add a new model, you must also add the API inference endpoint in [`llm_inference/model_inference.py`](./llm_inference/model_inference.py).

### Step 2.2: Create Your Router Class and Generate Prediction File

Create your own router class by inheriting from `BaseRouter` and implementing the `_get_prediction()` method. See [`router_inference/router/example_router.py`](./router_inference/router/example_router.py) for a complete example.

Then, modify [`router_inference/router/__init__.py`](./router_inference/router/__init__.py) to include your router class:

```python
# Import your router class
from router_inference.router.my_router import MyRouter

__all__ = ["BaseRouter", "ExampleRouter", "MyRouter"]
```

Finally, generate the prediction file:

```bash
uv run python ./router_inference/generate_prediction_file.py your-router [sub_10|full|robustness]
```

> [!NOTE]
> - The `<your-router>` argument must match your config filename (without the `.json` extension). For example, if your config file is `router_inference/config/my-router.json`, use `my-router` as the argument.
> - Your `_get_prediction()` method must return a model name that exists in your config file's `models` list. The base class will automatically validate this.

### Step 2.3: Validate Config and Prediction Files

```bash
uv run python ./router_inference/check_config_prediction_files.py your-router [sub_10|full|robustness]
```

This script checks: (1) all model names are valid, (2) prediction file has correct size (809 for `sub_10`, 8400 for `full`, 420 for `robustness`), and (3) all entries have valid `global_index`, `prompt`, and `prediction` fields.

## 3. Run LLM Inference

Run the inference script to make API calls for each query using the selected models:

```bash
uv run python ./llm_inference/run.py your-router
```

The script loads your prediction file, makes API calls using the models specified in the `prediction` field, and saves results incrementally. It uses cached results when available and saves progress after each query, so you can safely interrupt and resume. Results are saved to `./cached_results/` for reuse across routers.
> [!NOTE]
> - For robustness evaluation, we only measure the model-selection flip ratio after adding noise to the original prompt, so no additional LLM inference is required for this stage.

## 4. Run Router Evaluation

As the last step, run the evaluation script:

```bash
uv run python ./llm_evaluation/run.py your-router [sub_10|full|robustness]
```

> [!TIP]
> - Use `sub_10` or `full` to evaluate on those datasets.
> - Use `robustness` to run robustness-only evaluation (expects `<router_name>-robustness.json`).

# Submitting to the leaderboard

To get your router on the leaderboard, you can open a Pull Request with your router's prediction file to trigger our automated evaluation workflow. Details are as follows:

1. **Add your files**:
   - `router_inference/config/<router_name>.json` - Your router configuration
   - `router_inference/predictions/<router_name>.json` - Your prediction file with `generated_result` fields populated
   - `router_inference/predictions/<router_name>-robustness.json` - Your prediction file for robustness evaluation, no `generated_result` fields needed

   > [!NOTE]
   > **Routers that call LLMs themselves.** If your router calls an LLM to make its decision (a routing model, a classifier, voters, a critic, or the earlier steps of a cascade), record each call in the row's `router_usage` list as `{"model": ..., "input_tokens": ..., "output_tokens": ...}`, with an optional `purpose`. Count reasoning tokens in `output_tokens`. The evaluator adds these calls to the row's cost at each model's price. Check your total with `uv run python scripts/pricing/compute_cost.py <router_name>`.

2. **Open a Pull Request to `main` branch and call `/evaluate` in the PR comment**
   - When the PR is ready for evaluation, call `/evaluate` in the PR comment to trigger the evaluation workflow. See an example [here](https://github.com/RouteWorks/RouterArena/pull/71#issuecomment-3904936480).
   - Each PR can be evaluated up to 3 times; runs that fail don't count. Please run the evaluation locally first (section 4 above).
   - The automated workflow will:
     - Validate your submission
     - Run evaluation on the full dataset with the evaluation code on `main`. Only the three files above are taken from your branch, plus any new models you add to the price table (`model_cost/model_profiles.yaml` and the generated `model_cost/model_cost.json`) and `universal_model_names.py` (models already listed keep their price on `main`)
     - Post results as a comment on your PR
     - Update the leaderboard upon approval

The Figure below shows the evaluation pipeline.

<p align="center">
  <img src="images/pipeline.png" alt="RouterArena Evaluation Pipeline" width="700" />
</p>

# Contributing

We welcome and appreciate contributions and collaborations of any kind.

We use pre-commit to ensure a consistent coding style. You can set it up by

```bash
pip install pre-commit
pre-commit install
```

Before pushing your code, run the following and make sure your code passes all checks.

```bash
pre-commit run --all-files
```

# Contacts

Feel free to contact us for contributions and collaborations.

```
Yifan Lu (yifan.lu@rice.edu)
Rixin Liu (rixin.liu@rice.edu)
Jiarong Xing (jxing@rice.edu)
```

# Citation:
If you find our project helpful, please give us a star and cite us by:

```bibtax
@misc{lu2025routerarenaopenplatformcomprehensive,
  title        = {RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers},
  author       = {Yifan Lu and Rixin Liu and Jiayi Yuan and Xingqi Cui and Shenrun Zhang and Hongyi Liu and Jiarong Xing},
  year         = {2025},
  eprint       = {2510.00202},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2510.00202}
}
```
