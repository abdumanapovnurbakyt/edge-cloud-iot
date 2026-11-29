package kz.enu.edgecloud.cloud;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;

@WebMvcTest(InferenceController.class)
class InferenceControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @MockitoBean
    private CloudModel model;

    @Test
    void returnsModelAnswerForJpegBody() throws Exception {
        when(model.predict(any())).thenReturn(0.93);
        when(model.name()).thenReturn("test-model");

        mockMvc.perform(post("/infer")
                        .param("frameId", "cam-01-000001")
                        .contentType(MediaType.IMAGE_JPEG)
                        .content(new byte[] {1, 2, 3}))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.frameId").value("cam-01-000001"))
                .andExpect(jsonPath("$.probability").value(0.93))
                .andExpect(jsonPath("$.model").value("test-model"))
                .andExpect(jsonPath("$.inferenceMs").isNumber());
    }

    @Test
    void rejectsEmptyImage() throws Exception {
        mockMvc.perform(post("/infer")
                        .param("frameId", "f")
                        .contentType(MediaType.IMAGE_JPEG)
                        .content(new byte[0]))
                .andExpect(status().isBadRequest());

        verifyNoInteractions(model);
    }

    @Test
    void rejectsRequestWithoutFrameId() throws Exception {
        mockMvc.perform(post("/infer")
                        .contentType(MediaType.IMAGE_JPEG)
                        .content(new byte[] {1}))
                .andExpect(status().isBadRequest());
    }

    @Test
    void rejectsNonJpegContentType() throws Exception {
        mockMvc.perform(post("/infer")
                        .param("frameId", "f")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{}"))
                .andExpect(status().isUnsupportedMediaType());
    }
}
