package com.uc.drama.rec;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class RecApplicationTests {

    private static final ObjectMapper JSON = new ObjectMapper();

    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry registry) {
        Path module = Path.of(System.getProperty("user.dir"));
        Path root = module.getParent().getParent();
        registry.add("rec.data-dir", () -> root.resolve("data/seed").toString());
        registry.add("rec.artifacts-dir", () -> root.resolve("artifacts").toString());
        registry.add("rec.experiment-config", () -> root.resolve("conf/local/exp_layers.yaml").toString());
    }

    @Autowired
    private TestRestTemplate restTemplate;

    @Test
    void healthReportsLoadedDataAndArtifactVersion() throws Exception {
        ResponseEntity<String> response = restTemplate.getForEntity("/health", String.class);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        JsonNode body = JSON.readTree(response.getBody());
        assertThat(body.path("status").asText()).isEqualTo("UP");
        assertThat(body.path("users").asInt()).isGreaterThan(0);
        assertThat(body.path("dramas").asInt()).isGreaterThan(0);
        assertThat(body.path("model_version").asText()).isNotBlank();
    }

    @Test
    void recommendReturnsRankedItemsWithDebugAndRecalls() throws Exception {
        ResponseEntity<String> response = restTemplate.postForEntity(
                "/api/v1/recommend",
                Map.of("user_id", "u0001", "channel", "feed", "limit", 10, "debug", true),
                String.class);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        JsonNode body = JSON.readTree(response.getBody());
        assertThat(body.path("items").isArray()).isTrue();
        assertThat(body.path("items").size()).isGreaterThan(0);
        assertThat(body.path("exp_bucket").asText()).contains("rank_fusion=");
        assertThat(body.path("debug").path("recall_sizes").path("popular").asInt()).isGreaterThan(0);
        assertThat(body.path("items").get(0).path("rank_scores").has("next_ep")).isTrue();
    }

    @Test
    void coldUserGetsFallbackInsteadOfEmptyList() throws Exception {
        ResponseEntity<String> response = restTemplate.postForEntity(
                "/api/v1/recommend",
                Map.of("user_id", "brand_new_user", "channel", "feed", "limit", 5),
                String.class);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        JsonNode body = JSON.readTree(response.getBody());
        assertThat(body.path("items").size()).isGreaterThan(0);
        assertThat(body.path("degrade_flag").asBoolean()).isTrue();
        assertThat(body.path("degrade_reasons").toString()).contains("user_profile_miss");
    }
}
