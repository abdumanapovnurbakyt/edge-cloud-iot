# syntax=docker/dockerfile:1
#
# One image recipe for every Java service. The module is chosen with a build argument:
#   docker build -f deploy/Dockerfile --build-arg MODULE=edge-node .
# Build context is the repository root (see .dockerignore).

# ---- build: compile the module and the modules it depends on ----
FROM eclipse-temurin:21.0.13.1_2-jdk-noble AS build
# Without unzip, mvnw downloads the .tar.gz distribution, whose SHA-256 differs from the .zip
# checksum pinned in .mvn/wrapper/maven-wrapper.properties, and the build fails.
RUN apt-get update \
 && apt-get install -y --no-install-recommends unzip \
 && rm -rf /var/lib/apt/lists/*
ARG MODULE
WORKDIR /src
COPY . .
# The cache mount keeps ~/.m2 (Maven itself and all dependencies) between builds.
RUN --mount=type=cache,target=/root/.m2,sharing=locked \
    test -n "${MODULE}" \
 && sh mvnw -B -ntp -q -pl "${MODULE}" -am package -DskipTests \
 && cp "${MODULE}"/target/"${MODULE}"-*.jar /app.jar

# ---- runtime: JRE and the executable jar only ----
FROM eclipse-temurin:21.0.13.1_2-jre-noble
WORKDIR /app
COPY --from=build /app.jar app.jar
# Respect the container memory limit set in docker-compose.yml.
ENTRYPOINT ["java", "-XX:MaxRAMPercentage=75", "-jar", "/app/app.jar"]
