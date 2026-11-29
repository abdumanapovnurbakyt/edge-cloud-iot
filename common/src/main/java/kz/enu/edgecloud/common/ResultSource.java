package kz.enu.edgecloud.common;

/**
 * Where the final answer for a frame came from.
 */
public enum ResultSource {

    /** The policy accepted the edge answer. */
    EDGE,

    /** The frame was escalated and the cloud answered. */
    CLOUD,

    /** The frame was escalated, the cloud failed or timed out, the edge answer was used instead. */
    EDGE_FALLBACK
}
