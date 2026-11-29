package kz.enu.edgecloud.edge.cloud;

import kz.enu.edgecloud.common.CloudResult;
import org.springframework.http.MediaType;
import org.springframework.web.client.RestClient;

/**
 * Calls {@code POST /infer?frameId=...} of the cloud node with the raw JPEG as the request body.
 */
public final class HttpCloudClient implements CloudClient {

    private final RestClient restClient;

    /** @param restClient client with the cloud base URL and timeouts already configured */
    public HttpCloudClient(RestClient restClient) {
        this.restClient = restClient;
    }

    @Override
    public CloudResult infer(String frameId, byte[] jpeg) {
        CloudResult result = restClient.post()
                .uri(uri -> uri.path("/infer").queryParam("frameId", frameId).build())
                .contentType(MediaType.IMAGE_JPEG)
                .body(jpeg)
                .retrieve()
                .body(CloudResult.class);
        if (result == null) {
            throw new IllegalStateException("cloud returned an empty body");
        }
        return result;
    }
}
