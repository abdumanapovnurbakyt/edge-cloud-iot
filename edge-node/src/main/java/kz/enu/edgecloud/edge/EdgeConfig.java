package kz.enu.edgecloud.edge;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.http.HttpClient;
import kz.enu.edgecloud.edge.cloud.CloudClient;
import kz.enu.edgecloud.edge.cloud.HttpCloudClient;
import kz.enu.edgecloud.edge.journal.FrameJournal;
import kz.enu.edgecloud.edge.journal.JsonlFrameJournal;
import kz.enu.edgecloud.edge.model.EdgeModel;
import kz.enu.edgecloud.edge.model.StubEdgeModel;
import kz.enu.edgecloud.edge.pipeline.EdgePipeline;
import kz.enu.edgecloud.policy.OffloadingPolicy;
import kz.enu.edgecloud.policy.ThresholdPolicy;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.web.client.RestClient;

/**
 * Wires the edge node: model, policy, cloud client, journal and the processing pipeline.
 * The classes themselves know nothing about Spring, which keeps them easy to unit-test.
 */
@Configuration(proxyBeanMethods = false)
class EdgeConfig {

    @Bean
    EdgeModel edgeModel(EdgeProperties properties) {
        return new StubEdgeModel(properties.model().simulatedLatency(), properties.model().salt());
    }

    @Bean
    OffloadingPolicy offloadingPolicy(EdgeProperties properties) {
        return new ThresholdPolicy(properties.policy().threshold());
    }

    @Bean
    CloudClient cloudClient(RestClient.Builder builder, EdgeProperties properties) {
        EdgeProperties.Cloud cloud = properties.cloud();
        HttpClient httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(cloud.connectTimeout())
                .build();
        JdkClientHttpRequestFactory requestFactory = new JdkClientHttpRequestFactory(httpClient);
        requestFactory.setReadTimeout(cloud.readTimeout());
        return new HttpCloudClient(builder.baseUrl(cloud.baseUrl()).requestFactory(requestFactory).build());
    }

    @Bean
    JsonlFrameJournal frameJournal(EdgeProperties properties, ObjectMapper mapper) {
        return new JsonlFrameJournal(properties.journal().path(), mapper);
    }

    @Bean
    EdgePipeline edgePipeline(EdgeModel model, OffloadingPolicy policy, CloudClient cloud, FrameJournal journal,
                              EdgeProperties properties) {
        EdgePipeline pipeline = new EdgePipeline(model, policy, cloud, journal,
                properties.queueCapacity(), properties.inferenceThreads(), properties.cloudMaxConcurrency());
        pipeline.start();
        return pipeline;
    }
}
