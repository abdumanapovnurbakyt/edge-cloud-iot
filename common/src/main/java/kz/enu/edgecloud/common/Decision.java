package kz.enu.edgecloud.common;

/**
 * Action chosen by an offloading policy for a frame.
 */
public enum Decision {

    /** Accept the answer of the edge model: fast and free. */
    ACCEPT_EDGE,

    /** Send the frame to the cloud for a second opinion: more accurate, but slower and paid. */
    ESCALATE_CLOUD
}
