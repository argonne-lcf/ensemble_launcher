import os
from typing import Dict, Union

from ensemble_launcher.comm.pipe import ClientConnection, ServerConnection
from ensemble_launcher.ensemble.actor import Actor, action
from ensemble_launcher.logging import setup_logger

_ALCF_HTTP_PROXY_ENV = {
    "HTTP_PROXY": "http://proxy.alcf.anl.gov:3128",
    "HTTPS_PROXY": "http://proxy.alcf.anl.gov:3128",
    "http_proxy": "http://proxy.alcf.anl.gov:3128",
    "https_proxy": "http://proxy.alcf.anl.gov:3128",
    "ftp_proxy": "http://proxy.alcf.anl.gov:3128",
}


class OpenAIInference(Actor):
    def __init__(
        self,
        name: str,
        conn: Union[ServerConnection, ClientConnection],
        model: str,
        base_url: str,
        api_key: str,
        http_proxy_env: Dict = _ALCF_HTTP_PROXY_ENV,
        **kwargs,
    ):
        super().__init__(name, conn, **kwargs)
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.http_proxy_env = http_proxy_env
        self._openai_client = None

    async def on_start(self):
        if self.logger is None:
            self.logger = setup_logger(name=self._name)
        if self._openai_client is None:
            from openai import OpenAI

            os.environ.update(self.http_proxy_env)
            os.environ["no_proxy"] = "localhost,127.0.0.1"

            self._openai_client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            self.logger.info(f"OpenAI client connected to {self.base_url}")

    @action
    def generate(self, prompts="hello", temperature=0.0, max_tokens=1024):
        if isinstance(prompts, str):
            prompts = [prompts]
            single = True
        else:
            single = False

        results = []
        for prompt in prompts:
            response = self._openai_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
            )
            results.append(response.choices[0].message.content)

        return results[0] if single else results
