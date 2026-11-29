package kz.enu.edgecloud.edge.journal;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.ObjectWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import kz.enu.edgecloud.common.FrameRecord;

/**
 * Appends one JSON object per line (JSON Lines). The file is created on the first record
 * and flushed after every line, so the journal can be read while the node is running.
 */
public final class JsonlFrameJournal implements FrameJournal, AutoCloseable {

    private final Path path;
    private final ObjectWriter writer;
    private Writer out;

    public JsonlFrameJournal(Path path, ObjectMapper mapper) {
        this.path = path;
        this.writer = mapper.writerFor(FrameRecord.class);
    }

    public Path path() {
        return path;
    }

    @Override
    public synchronized void append(FrameRecord record) {
        try {
            if (out == null) {
                out = open();
            }
            out.write(writer.writeValueAsString(record));
            out.write('\n');
            out.flush();
        } catch (IOException e) {
            throw new UncheckedIOException("cannot write journal " + path, e);
        }
    }

    @Override
    public synchronized void close() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }

    private Writer open() throws IOException {
        Path parent = path.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        return Files.newBufferedWriter(path, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }
}
