package kz.enu.edgecloud.common;

/**
 * What happened to a frame on the edge node.
 */
public enum FrameStatus {

    /** The frame got a final answer (from the edge or from the cloud). */
    PROCESSED,

    /** The edge queue was full, the frame was discarded without inference. */
    DROPPED,

    /** Processing failed with an unexpected error. */
    FAILED
}
