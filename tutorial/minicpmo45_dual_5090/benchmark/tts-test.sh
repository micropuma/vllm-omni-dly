# 0卡占用的显存比较多，无法部署whisper模型
export SEED_TTS_EVAL_DEVICE=cpu

vllm bench serve \
  --omni \
  --port 8091 \
  --trust-remote-code \
  --max-concurrency 1 \
  --num-warmup 3 \
  --dataset-name seed-tts \
  --dataset-path /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/benchmark/datasets/tts/seedtts_testset \
  --num-prompts 32 \
  --no-oversample \
  --seed-tts-wer-eval \
  --seed-tts-wer-save-items \
  --model openbmb/MiniCPM-o-4_5 \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf \
  --extra_body '{"modalities": ["text", "audio"], "chat_template_kwargs": {"enable_thinking": false, "use_tts_template": true}}'