package kz.enu.edgecloud.edge.journal;

import kz.enu.edgecloud.common.FrameRecord;

/**
 * Per-frame journal. Implementations must be safe to call from several threads.
 */
@FunctionalInterface
public interface FrameJournal {

    void append(FrameRecord record);
}
