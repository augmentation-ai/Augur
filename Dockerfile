# SPDX-License-Identifier: Apache-2.0
FROM debian:trixie-slim AS fetch
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl
COPY scripts/install.sh /install.sh
RUN sh /install.sh --prefix /opt/augur
FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates
COPY --from=fetch /opt/augur/bin/ /usr/local/bin/
COPY LICENSE NOTICE /usr/share/doc/augur-ai/
ENV HOME=/tmp
USER 65534:65534
ENTRYPOINT ["augur"]
CMD ["--version"]
