package kz.enu.edgecloud.common;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * Pseudo-probability derived from a hash of the data. Used by stub models before real ones exist:
 * the same frame always gets the same score, different salts give independent scores.
 */
public final class DeterministicScore {

    private DeterministicScore() {
    }

    /** Returns a value in [0, 1) computed from SHA-256 of {@code salt} and {@code data}. */
    public static double of(byte[] data, String salt) {
        MessageDigest digest = sha256();
        digest.update(salt.getBytes(StandardCharsets.UTF_8));
        digest.update((byte) 0);
        digest.update(data);
        long bits = ByteBuffer.wrap(digest.digest()).getLong() >>> 11; // keep 53 bits, the precision of a double
        return bits * 0x1.0p-53;
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is required by every JDK", e);
        }
    }
}
