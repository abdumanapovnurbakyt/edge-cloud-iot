package kz.enu.edgecloud.cloud;

import kz.enu.edgecloud.common.CloudResult;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

/**
 * Second-opinion endpoint. The image travels as a raw {@code image/jpeg} body (no base64),
 * so the edge-to-cloud traffic equals the image size plus HTTP headers.
 */
@RestController
public class InferenceController {

    private final CloudModel model;

    public InferenceController(CloudModel model) {
        this.model = model;
    }

    @PostMapping(path = "/infer", consumes = MediaType.IMAGE_JPEG_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
    public CloudResult infer(@RequestParam String frameId, @RequestBody byte[] jpeg) {
        if (jpeg.length == 0) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "empty image");
        }
        long start = System.nanoTime();
        double probability = model.predict(jpeg);
        double inferenceMs = (System.nanoTime() - start) / 1_000_000.0;
        return new CloudResult(frameId, probability, inferenceMs, model.name());
    }
}
