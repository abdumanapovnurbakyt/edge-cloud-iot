package kz.enu.edgecloud.cloud;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Cloud node: runs the large model and answers second-opinion requests from the edge node.
 */
@SpringBootApplication
public class CloudNodeApplication {

    public static void main(String[] args) {
        SpringApplication.run(CloudNodeApplication.class, args);
    }
}
