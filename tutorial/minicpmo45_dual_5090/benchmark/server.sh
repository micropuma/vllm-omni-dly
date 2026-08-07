export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve /models/MiniCPM-o-4_5 --omni \
    --served-model-name openbmb/MiniCPM-o-4_5 \
    --trust-remote-code \
    --deploy-config /openbayes/home/workspace/vllm-omni-dly/tutorial/minicpmo45_dual_5090/deploy.yaml \
    --stage-init-timeout 600 \
    --host 0.0.0.0 --port 8091