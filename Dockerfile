# Multi-stage minimal pure-Rust build for Quokka
FROM rust:1.85-slim-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim
LABEL org.opencontainers.image.title="Quokka" \
      org.opencontainers.image.description="Open-source pure-Rust security scanner and backdoor forensics engine for open-weight AI models" \
      org.opencontainers.image.url="https://github.com/MR-pentestGuy/Quokka" \
      org.opencontainers.image.source="https://github.com/MR-pentestGuy/Quokka" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system quokka \
    && useradd --system --gid quokka --home-dir /home/quokka --create-home --shell /usr/sbin/nologin quokka \
    && mkdir -p /workspace \
    && chown quokka:quokka /workspace

COPY --from=builder /src/target/release/quokka /usr/local/bin/quokka

USER quokka
WORKDIR /workspace
ENTRYPOINT ["quokka"]
CMD ["--help"]
