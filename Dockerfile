# Build SIBIDI for Linux x86_64
FROM debian:bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY engine.cpp ./engine.cpp
RUN g++ -O3 -DNDEBUG -std=c++17 -pthread engine.cpp -o /sibidi

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 && rm -rf /var/lib/apt/lists/*
WORKDIR /engine
COPY --from=build /sibidi /usr/local/bin/sibidi
COPY sibidi.nnue /engine/sibidi.nnue
ENTRYPOINT ["/usr/local/bin/sibidi"]
