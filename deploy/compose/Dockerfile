FROM gradle:8.14-jdk17 AS build

WORKDIR /workspace
COPY online/rec-server-java ./online/rec-server-java
RUN cd online/rec-server-java && gradle --no-daemon installDist

FROM eclipse-temurin:17-jre

WORKDIR /app
COPY --from=build /workspace/online/rec-server-java/build/install/rec-server /app/rec-server
COPY data /app/data
COPY conf /app/conf
COPY artifacts /app/artifacts

ENV SERVER_PORT=8080 \
    REC_DATA_DIR=/app/data/seed \
    REC_ARTIFACTS_DIR=/app/artifacts \
    REC_EXPERIMENT_CONFIG=/app/conf/local/exp_layers.yaml \
    REC_ADMIN_TOKEN=local-admin-token

EXPOSE 8080
ENTRYPOINT ["/app/rec-server/bin/rec-server", "--spring.config.additional-location=/app/conf/local/"]
