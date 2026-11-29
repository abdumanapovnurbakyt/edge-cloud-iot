package kz.enu.edgecloud.edge.journal;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import kz.enu.edgecloud.common.Decision;
import kz.enu.edgecloud.common.FrameRecord;
import kz.enu.edgecloud.common.FrameStatus;
import kz.enu.edgecloud.common.ResultSource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class JsonlFrameJournalTest {

    private final ObjectMapper mapper = new ObjectMapper();

    @TempDir
    Path tempDir;

    @Test
    void writesOneJsonObjectPerLineAndCreatesDirectories() throws Exception {
        Path path = tempDir.resolve("run-1/frames.jsonl");
        FrameRecord accepted = record("cam-01-000001", Decision.ACCEPT_EDGE, null);
        FrameRecord escalated = record("cam-01-000002", Decision.ESCALATE_CLOUD, 25.5);

        try (JsonlFrameJournal journal = new JsonlFrameJournal(path, mapper)) {
            journal.append(accepted);
            journal.append(escalated);
        }

        List<String> lines = Files.readAllLines(path, StandardCharsets.UTF_8);
        assertThat(lines).hasSize(2);
        assertThat(lines.getFirst()).contains("\"networkMs\":null");
        assertThat(mapper.readValue(lines.get(0), FrameRecord.class)).isEqualTo(accepted);
        assertThat(mapper.readValue(lines.get(1), FrameRecord.class)).isEqualTo(escalated);
    }

    @Test
    void doesNotCreateFileWithoutRecords() throws Exception {
        Path path = tempDir.resolve("frames.jsonl");

        new JsonlFrameJournal(path, mapper).close();

        assertThat(path).doesNotExist();
    }

    private static FrameRecord record(String frameId, Decision decision, Double networkMs) {
        return new FrameRecord(frameId, "cam-01", 1, 1000, 1_700_000_000_000L, FrameStatus.PROCESSED,
                "THRESHOLD(0.80)", 0, 0.7, 0.7, decision, null, 1, ResultSource.EDGE, null,
                1.5, 30.0, networkMs, null, 32.0, 40.0);
    }
}
