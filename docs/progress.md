# Ход работ

| Этап | Статус | Дата |
| --- | --- | --- |
| 0. Каркас репозитория | Выполнен локально; сборка в GitHub Actions — после первого push | 2026-11-15 |
| 1. Сквозной стенд на заглушках | Не начат | |
| 2. Данные и модели | Не начат | |
| 3. Реальный инференс в Java | Не начат | |
| 4. Политики и офлайн-симулятор | Не начат | |
| 5. Docker-эмуляция среды | Не начат | |
| 6. Эксперименты и анализ | Не начат | |
| 7. Демонстрация и документация | Не начат | |

---

## Этап 0. Каркас репозитория — 2026-11-15

**Что сделано**

- Maven Wrapper 3.3.4 (`mvnw`, `mvnw.cmd`, режим `only-script`) на Maven 3.9.16
  с проверкой SHA-256 дистрибутива.
- Родительский `pom.xml`: Java 21, BOM Spring Boot 3.5.16 через `import`, закреплённые версии
  плагинов, проверка версий JDK и Maven (maven-enforcer-plugin). Общие тестовые зависимости —
  JUnit 5 и AssertJ. Обоснование — в `decisions.md` (Р-001, Р-002).
- Шесть модулей:
  - `common`, `policy`, `simulator` — чистая Java, пока только описание пакета;
  - `camera-sim`, `edge-node`, `cloud-node` — минимальные приложения Spring Boot,
    в каждом smoke-тест, который поднимает контекст и проверяет имя приложения из `application.yml`.
- Зависимости между модулями заданы сразу (`policy` → `common`; `simulator`, `edge-node` →
  `common`, `policy`; `camera-sim`, `cloud-node` → `common`).
- Тесты Spring-модулей подключают Mockito как Java-агент: так JDK 21 не предупреждает
  о динамической загрузке агентов. Вывод тестов пишется в файлы `target/surefire-reports`,
  поэтому консоль `-q verify` остаётся чистой.
- `.gitignore`, `.gitattributes` (LF для `mvnw`, CRLF для `*.cmd`/`*.ps1`).
- GitHub Actions `.github/workflows/build.yml`: `./mvnw -B -ntp verify` на каждый push
  и pull request; при падении выкладываются отчёты тестов.
- README и заготовки `docs/`: `architecture.md`, `decisions.md`, `progress.md`, `experiment-log.md`.

**Ключевые цифры**

- `.\mvnw.cmd -q verify` проходит: 7 проектов в реакторе (родитель + 6 модулей), 3 теста, 0 ошибок.
- `clean verify` на локальной машине — 16 с (зависимости уже в кеше `~\.m2`).

**Открытые вопросы**

- Сборку в GitHub Actions проверить после первого push.
- В системном `PATH` первым стоит неработающий `java.exe` из
  `C:\Program Files\Common Files\Oracle\Java\javapath`. Сборке он не мешает, потому что
  `mvnw.cmd` берёт JDK из `JAVA_HOME`, но этот путь лучше удалить из `PATH`.
- Spring Boot 3.5 — последняя ветка линейки 3.x (см. Р-002). Пока остаёмся на ней.
