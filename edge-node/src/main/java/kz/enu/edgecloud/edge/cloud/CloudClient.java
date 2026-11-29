package kz.enu.edgecloud.edge.cloud;

import kz.enu.edgecloud.common.CloudResult;

/**
 * Sends a frame to the cloud node for a second opinion.
 */
@FunctionalInterface
public interface CloudClient {

    /**
     * @throws RuntimeException if the cloud is unreachable, times out or answers with an error
     */
    CloudResult infer(String frameId, byte[] jpeg);
}
